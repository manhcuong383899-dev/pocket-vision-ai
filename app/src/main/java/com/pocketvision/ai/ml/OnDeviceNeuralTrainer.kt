package com.pocketvision.ai.ml

import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Pure-Kotlin On-Device Multi-Layer Neural Network Trainer & Inference Engine.
 *
 * Implements genuine mini-batch Backpropagation over semantic visual embeddings with:
 * - Configurable hidden layers (Linear Softmax, 1-Layer MLP, 2-Layer Deep MLP)
 * - ReLU activations + Inverted Dropout regularization
 * - Numerically stable Softmax + Label-Smoothed Cross-Entropy loss
 * - AdamW (bias-corrected 1st/2nd moments + decoupled weight decay) & SGD+Momentum
 * - Cosine Annealing Learning Rate schedule
 * - Sample-grouped Stratified Train/Validation split (zero augmentation leakage)
 * - Class Prototype Centroids for Out-of-Distribution (unknown object) detection
 * - Continual / Incremental fine-tuning from previous weights
 */
object OnDeviceNeuralTrainer {

    private class MutableLayer(
        val inDim: Int,
        val outDim: Int,
        val weights: FloatArray,
        val biases: FloatArray
    ) {
        val gradW = FloatArray(inDim * outDim)
        val gradB = FloatArray(outDim)

        // Optimizer states (AdamW m/v or SGD velocity)
        val mW = FloatArray(inDim * outDim)
        val vW = FloatArray(inDim * outDim)
        val mB = FloatArray(outDim)
        val vB = FloatArray(outDim)

        fun zeroGrad() {
            gradW.fill(0f)
            gradB.fill(0f)
        }
    }

    fun normalizeL2(vec: FloatArray): FloatArray {
        var sumSq = 0.0
        for (v in vec) {
            sumSq += (v * v).toDouble()
        }
        val norm = sqrt(sumSq).toFloat()
        if (norm < 1e-8f) return vec.copyOf()
        val out = FloatArray(vec.size)
        for (i in vec.indices) {
            out[i] = vec[i] / norm
        }
        return out
    }

    fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        if (a.size != b.size || a.isEmpty()) return 0f
        var dot = 0f
        var normA = 0f
        var normB = 0f
        for (i in a.indices) {
            dot += a[i] * b[i]
            normA += a[i] * a[i]
            normB += b[i] * b[i]
        }
        val denom = sqrt(normA) * sqrt(normB)
        return if (denom < 1e-8f) 0f else (dot / denom).coerceIn(-1f, 1f)
    }

    fun countParameters(inputDim: Int, hiddenLayers: List<Int>, numClasses: Int): Int {
        val dims = buildList {
            add(inputDim)
            addAll(hiddenLayers)
            add(numClasses)
        }
        var total = 0
        for (i in 0 until dims.size - 1) {
            total += dims[i] * dims[i + 1] + dims[i + 1]
        }
        return total
    }

    suspend fun train(
        workspaceId: String,
        backbone: BackboneType,
        classIds: List<String>,
        classNames: List<String>,
        classColors: List<Long>,
        samples: List<TrainingSampleVector>,
        hyperparams: TrainingHyperparams,
        initialSnapshot: TrainedModelSnapshot? = null,
        seed: Long = 42L,
        onEpochProgress: (EpochMetrics) -> Unit = {}
    ): TrainedModelSnapshot {
        require(classIds.size >= 2) { "Cần ít nhất 2 nhãn (lớp) để huấn luyện mô hình phân loại." }
        require(samples.isNotEmpty()) { "Chưa có dữ liệu ảnh nào để huấn luyện." }

        val numClasses = classIds.size
        val inputDim = backbone.embeddingDim
        val rng = Random(seed)
        val startTimeMs = System.currentTimeMillis()

        // 1. Stratified split by sampleId so augmented views never leak between train and val
        val byClass = samples.groupBy { it.classIndex }
        for (c in 0 until numClasses) {
            val count = byClass[c]?.size ?: 0
            require(count >= 1) {
                "Nhãn '${classNames[c]}' chưa có ảnh nào. Hãy thêm ít nhất 1-3 ảnh cho mỗi nhãn."
            }
        }

        val trainPairs = ArrayList<Pair<FloatArray, Int>>()
        val valPairs = ArrayList<Pair<FloatArray, Int>>()

        for (c in 0 until numClasses) {
            val classSamples = byClass[c].orEmpty().shuffled(rng)
            val valCount = if (classSamples.size >= 5) max(1, (classSamples.size * 0.2f).toInt()) else 0
            val trainCount = classSamples.size - valCount

            for (idx in classSamples.indices) {
                val sample = classSamples[idx]
                val normalizedViews = sample.views.map { normalizeL2(it) }
                if (idx < trainCount) {
                    if (hyperparams.useAugmentation) {
                        for (view in normalizedViews) {
                            trainPairs.add(view to c)
                        }
                    } else {
                        trainPairs.add(normalizedViews.first() to c)
                    }
                } else {
                    // Validation strictly uses the clean primary view
                    valPairs.add(normalizedViews.first() to c)
                }
            }
        }

        val evalPairs = if (valPairs.isNotEmpty()) valPairs else samples.map {
            normalizeL2(it.views.first()) to it.classIndex
        }

        // 2. Build network layers (optionally warm-starting for continual fine-tuning)
        val dims = buildList {
            add(inputDim)
            addAll(hyperparams.architecture.hiddenLayers)
            add(numClasses)
        }

        val canWarmStart = initialSnapshot != null &&
            initialSnapshot.backbone == backbone &&
            initialSnapshot.classIds == classIds &&
            initialSnapshot.layers.size == dims.size - 1 &&
            initialSnapshot.layers.indices.all { i ->
                initialSnapshot.layers[i].inDim == dims[i] &&
                    initialSnapshot.layers[i].outDim == dims[i + 1]
            }

        val layers = ArrayList<MutableLayer>(dims.size - 1)
        for (l in 0 until dims.size - 1) {
            val inD = dims[l]
            val outD = dims[l + 1]
            if (canWarmStart && initialSnapshot != null) {
                val prev = initialSnapshot.layers[l]
                layers.add(
                    MutableLayer(
                        inDim = inD,
                        outDim = outD,
                        weights = prev.weights.copyOf(),
                        biases = prev.biases.copyOf()
                    )
                )
            } else {
                // He/Kaiming Normal initialization
                val scale = sqrt(2.0 / inD.toDouble()).toFloat()
                val w = FloatArray(inD * outD) { nextGaussian(rng) * scale }
                val b = FloatArray(outD) { 0f }
                layers.add(MutableLayer(inD, outD, w, b))
            }
        }

        // 3. Training Loop (Mini-batch Backpropagation)
        val totalEpochs = hyperparams.epochs.coerceIn(5, 500)
        val batchSize = hyperparams.batchSize.coerceIn(4, 128)
        val smoothing = hyperparams.labelSmoothing.coerceIn(0f, 0.2f)
        val smoothOff = smoothing / numClasses.toFloat()
        val smoothOn = (1f - smoothing) + smoothOff
        val dropoutP = if (layers.size > 1) hyperparams.dropoutRate.coerceIn(0f, 0.5f) else 0f
        val keepProb = 1f - dropoutP

        val history = ArrayList<EpochMetrics>(totalEpochs)
        var adamStep = 0

        // Pre-allocate buffers per layer for forward/backward activations
        val preActivations = Array(layers.size) { FloatArray(layers[it].outDim) }
        val postActivations = Array(layers.size) { FloatArray(layers[it].outDim) }
        val dropoutMasks = Array(layers.size) { FloatArray(layers[it].outDim) }
        val deltaBuffers = Array(layers.size) { FloatArray(layers[it].outDim) }

        for (epoch in 1..totalEpochs) {
            currentCoroutineContext().ensureActive()

            // Cosine annealing LR with 10% floor so late epochs still refine cleanly
            val progress = (epoch - 1).toDouble() / max(1, totalEpochs - 1).toDouble()
            val cosineFactor = 0.10 + 0.90 * 0.5 * (1.0 + cos(PI * progress))
            val currentLr = (hyperparams.learningRate * cosineFactor).toFloat()

            trainPairs.shuffle(rng)

            var epochLossSum = 0.0
            var trainCorrect = 0

            var batchStart = 0
            while (batchStart < trainPairs.size) {
                val batchEnd = min(batchStart + batchSize, trainPairs.size)
                val currentBatchCount = batchEnd - batchStart
                val invBatch = 1f / currentBatchCount.toFloat()

                for (layer in layers) layer.zeroGrad()

                for (idx in batchStart until batchEnd) {
                    val (inputVec, targetClass) = trainPairs[idx]

                    // --- FORWARD PASS ---
                    var prevAct = inputVec
                    for (l in layers.indices) {
                        val layer = layers[l]
                        val z = preActivations[l]
                        val a = postActivations[l]
                        val mask = dropoutMasks[l]
                        val w = layer.weights
                        val b = layer.biases
                        val inD = layer.inDim
                        val outD = layer.outDim
                        val isLast = (l == layers.lastIndex)

                        for (o in 0 until outD) {
                            var sum = b[o]
                            val rowOffset = o * inD
                            for (i in 0 until inD) {
                                sum += w[rowOffset + i] * prevAct[i]
                            }
                            z[o] = sum
                            if (!isLast) {
                                // ReLU + Inverted Dropout
                                if (sum > 0f) {
                                    if (dropoutP > 0f) {
                                        val keep = if (rng.nextFloat() < keepProb) 1f / keepProb else 0f
                                        mask[o] = keep
                                        a[o] = sum * keep
                                    } else {
                                        mask[o] = 1f
                                        a[o] = sum
                                    }
                                } else {
                                    mask[o] = 0f
                                    a[o] = 0f
                                }
                            }
                        }
                        if (!isLast) {
                            prevAct = a
                        }
                    }

                    // Softmax on final layer preActivations
                    val logits = preActivations.last()
                    val probs = postActivations.last()
                    var maxLogit = logits[0]
                    for (c in 1 until numClasses) {
                        if (logits[c] > maxLogit) maxLogit = logits[c]
                    }
                    var sumExp = 0f
                    for (c in 0 until numClasses) {
                        val e = exp((logits[c] - maxLogit).coerceIn(-60f, 0f))
                        probs[c] = e
                        sumExp += e
                    }
                    var predClass = 0
                    var bestProb = -1f
                    for (c in 0 until numClasses) {
                        probs[c] /= sumExp
                        if (probs[c] > bestProb) {
                            bestProb = probs[c]
                            predClass = c
                        }
                    }
                    if (predClass == targetClass) trainCorrect++

                    // Label-smoothed Cross-Entropy Loss
                    var sampleLoss = 0.0
                    val outDelta = deltaBuffers.last()
                    for (c in 0 until numClasses) {
                        val targetProb = if (c == targetClass) smoothOn else smoothOff
                        val clampedP = probs[c].coerceIn(1e-7f, 1f)
                        sampleLoss -= targetProb * ln(clampedP.toDouble())
                        outDelta[c] = (probs[c] - targetProb) * invBatch
                    }
                    epochLossSum += sampleLoss

                    // --- BACKWARD PASS ---
                    for (l in layers.lastIndex downTo 0) {
                        val layer = layers[l]
                        val delta = deltaBuffers[l]
                        val layerInput = if (l == 0) inputVec else postActivations[l - 1]
                        val inD = layer.inDim
                        val outD = layer.outDim
                        val gW = layer.gradW
                        val gB = layer.gradB
                        val w = layer.weights

                        // Accumulate parameter gradients: dW += delta (x) layerInput, db += delta
                        for (o in 0 until outD) {
                            val d = delta[o]
                            gB[o] += d
                            if (d != 0f) {
                                val rowOffset = o * inD
                                for (i in 0 until inD) {
                                    gW[rowOffset + i] += d * layerInput[i]
                                }
                            }
                        }

                        // Propagate gradient to previous hidden layer
                        if (l > 0) {
                            val prevDelta = deltaBuffers[l - 1]
                            val prevMask = dropoutMasks[l - 1]
                            val prevZ = preActivations[l - 1]
                            prevDelta.fill(0f)

                            for (o in 0 until outD) {
                                val d = delta[o]
                                if (d != 0f) {
                                    val rowOffset = o * inD
                                    for (i in 0 until inD) {
                                        prevDelta[i] += w[rowOffset + i] * d
                                    }
                                }
                            }
                            for (i in 0 until inD) {
                                prevDelta[i] = if (prevZ[i] > 0f) prevDelta[i] * prevMask[i] else 0f
                            }
                        }
                    }
                }

                // --- OPTIMIZER STEP ---
                adamStep++
                applyOptimizerStep(
                    layers = layers,
                    optimizer = hyperparams.optimizer,
                    lr = currentLr,
                    weightDecay = hyperparams.weightDecay,
                    adamStep = adamStep
                )

                batchStart = batchEnd
            }

            val trainLoss = (epochLossSum / trainPairs.size.toDouble()).toFloat()
            val trainAcc = trainCorrect.toFloat() / trainPairs.size.toFloat()
            val valAcc = evaluateAccuracy(layers, evalPairs)
            val metrics = EpochMetrics(
                epoch = epoch,
                totalEpochs = totalEpochs,
                trainLoss = trainLoss,
                trainAccuracy = trainAcc,
                valAccuracy = valAcc,
                learningRate = currentLr,
                elapsedMs = System.currentTimeMillis() - startTimeMs
            )
            history.add(metrics)
            onEpochProgress(metrics)
        }

        // 4. Compute L2-normalized class prototype centroids for Out-of-Distribution detection
        val centroids = List(numClasses) { c ->
            val sumVec = FloatArray(inputDim)
            val cSamples = byClass[c].orEmpty()
            for (s in cSamples) {
                val normV = normalizeL2(s.views.first())
                for (i in 0 until inputDim) {
                    sumVec[i] += normV[i]
                }
            }
            normalizeL2(sumVec)
        }

        // 5. Compute per-class accuracy across all collected primary samples
        val perClassReport = (0 until numClasses).map { c ->
            val cSamples = byClass[c].orEmpty()
            var correct = 0
            for (s in cSamples) {
                val probs = forwardInference(layers, normalizeL2(s.views.first()))
                val pred = probs.indices.maxByOrNull { probs[it] } ?: 0
                if (pred == c) correct++
            }
            ClassTrainingReport(
                classId = classIds[c],
                className = classNames[c],
                sampleCount = cSamples.size,
                accuracy = if (cSamples.isEmpty()) 0f else correct.toFloat() / cSamples.size.toFloat()
            )
        }

        val finalMetrics = history.last()
        val totalDuration = max(1L, System.currentTimeMillis() - startTimeMs)

        return TrainedModelSnapshot(
            workspaceId = workspaceId,
            backbone = backbone,
            hyperparams = hyperparams,
            classIds = classIds,
            classNames = classNames,
            classColors = classColors,
            layers = layers.map {
                DenseLayerSnapshot(
                    inDim = it.inDim,
                    outDim = it.outDim,
                    weights = it.weights.copyOf(),
                    biases = it.biases.copyOf()
                )
            },
            classCentroids = centroids,
            trainableParameters = countParameters(
                inputDim,
                hyperparams.architecture.hiddenLayers,
                numClasses
            ),
            totalSamplesUsed = samples.size,
            augmentedVectorsUsed = trainPairs.size,
            finalTrainLoss = finalMetrics.trainLoss,
            finalTrainAccuracy = finalMetrics.trainAccuracy,
            finalValAccuracy = finalMetrics.valAccuracy,
            trainingDurationMs = totalDuration,
            trainedAtEpochMs = System.currentTimeMillis(),
            history = history,
            perClassReport = perClassReport
        )
    }

    /**
     * Runs ultra-fast forward pass + prototype similarity check on an extracted feature vector.
     */
    fun predict(
        model: TrainedModelSnapshot,
        rawEmbedding: FloatArray,
        confidenceThreshold: Float = 0.55f,
        minCosineSimilarity: Float = 0.32f,
        backboneTimeMs: Long = 0L
    ): InferenceResult {
        val t0 = System.nanoTime()
        val normInput = normalizeL2(rawEmbedding)
        val probs = forwardSnapshot(model.layers, normInput)

        val predictions = model.classIds.indices.map { c ->
            val sim = if (c < model.classCentroids.size) {
                cosineSimilarity(normInput, model.classCentroids[c])
            } else {
                0f
            }
            ClassPrediction(
                classId = model.classIds[c],
                className = model.classNames[c],
                colorArgb = model.classColors.getOrElse(c) { 0xFF38BDF8 },
                probability = probs[c],
                cosineSimilarity = sim
            )
        }.sortedByDescending { it.probability }

        val top = predictions.firstOrNull()
        val uncertainReason = when {
            top == null -> "Chưa có kết quả"
            top.cosineSimilarity < minCosineSimilarity ->
                "Vật thể lạ (độ tương đồng đặc trưng thấp ${(top.cosineSimilarity * 100).toInt()}%)"
            top.probability < confidenceThreshold ->
                "Độ tự tin thấp (${(top.probability * 100).toInt()}% < ${(confidenceThreshold * 100).toInt()}%)"
            else -> null
        }

        val headMs = (System.nanoTime() - t0) / 1_000_000L
        return InferenceResult(
            predictions = predictions,
            topPrediction = top,
            isUncertain = uncertainReason != null,
            uncertaintyReason = uncertainReason,
            inferenceTimeMs = backboneTimeMs + headMs
        )
    }

    private fun applyOptimizerStep(
        layers: List<MutableLayer>,
        optimizer: OptimizerType,
        lr: Float,
        weightDecay: Float,
        adamStep: Int
    ) {
        when (optimizer) {
            OptimizerType.ADAMW -> {
                val beta1 = 0.9f
                val beta2 = 0.999f
                val eps = 1e-8f
                val biasCorr1 = 1f - beta1.pow(adamStep)
                val biasCorr2 = 1f - beta2.pow(adamStep)

                for (layer in layers) {
                    val w = layer.weights
                    val gW = layer.gradW
                    val mW = layer.mW
                    val vW = layer.vW
                    for (i in w.indices) {
                        val g = gW[i].coerceIn(-5f, 5f)
                        mW[i] = beta1 * mW[i] + (1f - beta1) * g
                        vW[i] = beta2 * vW[i] + (1f - beta2) * g * g
                        val mHat = mW[i] / biasCorr1
                        val vHat = vW[i] / biasCorr2
                        w[i] = w[i] * (1f - lr * weightDecay) - lr * (mHat / (sqrt(vHat) + eps))
                    }

                    val b = layer.biases
                    val gB = layer.gradB
                    val mB = layer.mB
                    val vB = layer.vB
                    for (i in b.indices) {
                        val g = gB[i].coerceIn(-5f, 5f)
                        mB[i] = beta1 * mB[i] + (1f - beta1) * g
                        vB[i] = beta2 * vB[i] + (1f - beta2) * g * g
                        val mHat = mB[i] / biasCorr1
                        val vHat = vB[i] / biasCorr2
                        b[i] -= lr * (mHat / (sqrt(vHat) + eps))
                    }
                }
            }

            OptimizerType.SGD_MOMENTUM -> {
                val momentum = 0.9f
                // Scale LR slightly higher for SGD on L2-normalized features so user sliders work naturally
                val effectiveLr = (lr * 8f).coerceAtMost(0.25f)
                for (layer in layers) {
                    val w = layer.weights
                    val gW = layer.gradW
                    val vW = layer.mW
                    for (i in w.indices) {
                        val g = gW[i].coerceIn(-5f, 5f) + weightDecay * w[i]
                        vW[i] = momentum * vW[i] + g
                        w[i] -= effectiveLr * vW[i]
                    }

                    val b = layer.biases
                    val gB = layer.gradB
                    val vB = layer.mB
                    for (i in b.indices) {
                        val g = gB[i].coerceIn(-5f, 5f)
                        vB[i] = momentum * vB[i] + g
                        b[i] -= effectiveLr * vB[i]
                    }
                }
            }
        }
    }

    private fun evaluateAccuracy(
        layers: List<MutableLayer>,
        dataset: List<Pair<FloatArray, Int>>
    ): Float {
        if (dataset.isEmpty()) return 0f
        var correct = 0
        for ((vec, target) in dataset) {
            val probs = forwardInference(layers, vec)
            var bestIdx = 0
            var bestVal = probs[0]
            for (c in 1 until probs.size) {
                if (probs[c] > bestVal) {
                    bestVal = probs[c]
                    bestIdx = c
                }
            }
            if (bestIdx == target) correct++
        }
        return correct.toFloat() / dataset.size.toFloat()
    }

    private fun forwardInference(layers: List<MutableLayer>, input: FloatArray): FloatArray {
        var act = input
        for (l in layers.indices) {
            val layer = layers[l]
            val out = FloatArray(layer.outDim)
            val w = layer.weights
            val b = layer.biases
            val inD = layer.inDim
            val isLast = (l == layers.lastIndex)
            for (o in 0 until layer.outDim) {
                var sum = b[o]
                val rowOffset = o * inD
                for (i in 0 until inD) {
                    sum += w[rowOffset + i] * act[i]
                }
                out[o] = if (isLast) sum else max(0f, sum)
            }
            act = out
        }
        return softmaxInPlace(act)
    }

    private fun forwardSnapshot(layers: List<DenseLayerSnapshot>, input: FloatArray): FloatArray {
        var act = input
        for (l in layers.indices) {
            val layer = layers[l]
            val out = FloatArray(layer.outDim)
            val w = layer.weights
            val b = layer.biases
            val inD = layer.inDim
            val isLast = (l == layers.lastIndex)
            for (o in 0 until layer.outDim) {
                var sum = b[o]
                val rowOffset = o * inD
                for (i in 0 until inD) {
                    sum += w[rowOffset + i] * act[i]
                }
                out[o] = if (isLast) sum else max(0f, sum)
            }
            act = out
        }
        return softmaxInPlace(act)
    }

    private fun softmaxInPlace(logits: FloatArray): FloatArray {
        if (logits.isEmpty()) return logits
        var maxL = logits[0]
        for (i in 1 until logits.size) {
            if (logits[i] > maxL) maxL = logits[i]
        }
        var sum = 0f
        for (i in logits.indices) {
            val e = exp((logits[i] - maxL).coerceIn(-60f, 0f))
            logits[i] = e
            sum += e
        }
        if (sum > 0f) {
            for (i in logits.indices) {
                logits[i] /= sum
            }
        }
        return logits
    }

    private fun nextGaussian(rng: Random): Float {
        // Box-Muller transform
        val u1 = rng.nextDouble(1e-7, 1.0)
        val u2 = rng.nextDouble()
        return (sqrt(-2.0 * ln(u1)) * cos(2.0 * PI * u2)).toFloat()
    }
}
