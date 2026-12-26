package com.pocketvision.ai.ml

import kotlinx.coroutines.test.runTest
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.random.Random

class OnDeviceNeuralTrainerTest {

    private fun generateSyntheticClusterSamples(
        numClasses: Int,
        samplesPerClass: Int,
        dim: Int,
        seed: Int = 123
    ): Pair<List<FloatArray>, List<TrainingSampleVector>> {
        val rng = Random(seed)
        val prototypes = List(numClasses) { c ->
            val proto = FloatArray(dim) { idx ->
                if (idx % numClasses == c) 1.5f + rng.nextFloat() * 0.5f else (rng.nextFloat() - 0.5f) * 0.2f
            }
            OnDeviceNeuralTrainer.normalizeL2(proto)
        }

        val samples = ArrayList<TrainingSampleVector>()
        for (c in 0 until numClasses) {
            for (s in 0 until samplesPerClass) {
                val views = List(3) { v ->
                    val noisy = FloatArray(dim) { i ->
                        prototypes[c][i] + (rng.nextFloat() - 0.5f) * (0.25f + 0.05f * v)
                    }
                    OnDeviceNeuralTrainer.normalizeL2(noisy)
                }
                samples.add(
                    TrainingSampleVector(
                        sampleId = "c${c}_s$s",
                        classIndex = c,
                        views = views
                    )
                )
            }
        }
        return prototypes to samples
    }

    @Test
    fun `MLP AdamW backpropagation converges to high accuracy and detects OOD`() = runTest {
        val backbone = BackboneType.MOBILENET_V3_SMALL // 1024-dim
        val (prototypes, samples) = generateSyntheticClusterSamples(
            numClasses = 3,
            samplesPerClass = 8,
            dim = backbone.embeddingDim
        )

        val progressLog = mutableListOf<EpochMetrics>()
        val model = OnDeviceNeuralTrainer.train(
            workspaceId = "ws_test",
            backbone = backbone,
            classIds = listOf("cup", "keys", "plant"),
            classNames = listOf("Cốc cà phê", "Chìa khóa", "Cây xanh"),
            classColors = listOf(0xFF38BDF8, 0xFF10B981, 0xFFA78BFA),
            samples = samples,
            hyperparams = TrainingHyperparams(
                architecture = NetworkArchitecture.MLP_128,
                optimizer = OptimizerType.ADAMW,
                epochs = 35,
                learningRate = 0.003f,
                useAugmentation = true
            ),
            onEpochProgress = { progressLog.add(it) }
        )

        assertEquals(35, progressLog.size)
        // Loss must decrease meaningfully from epoch 1 to epoch 35
        assertTrue(
            "Expected final loss (${model.finalTrainLoss}) < initial loss (${progressLog.first().trainLoss})",
            model.finalTrainLoss < progressLog.first().trainLoss
        )
        assertTrue("Expected >= 95% val accuracy, got ${model.finalValAccuracy}", model.finalValAccuracy >= 0.95f)

        // Verify exact prediction on each class prototype
        for (c in 0 until 3) {
            val pred = OnDeviceNeuralTrainer.predict(model, prototypes[c])
            assertNotNull(pred.topPrediction)
            assertEquals(model.classIds[c], pred.topPrediction?.classId)
            assertFalse("In-distribution sample should not be uncertain", pred.isUncertain)
        }

        // Verify Out-of-Distribution (orthogonal / inverted vector) triggers uncertainty warning
        val alienVector = FloatArray(backbone.embeddingDim) { i ->
            -(prototypes[0][i] + prototypes[1][i] + prototypes[2][i])
        }
        val oodPred = OnDeviceNeuralTrainer.predict(model, alienVector)
        assertTrue("Alien vector should be flagged uncertain", oodPred.isUncertain)

        // Verify JSON serialization roundtrip preserves weights & predictions
        val encoded = Json.encodeToString(model)
        val decoded = Json.decodeFromString<TrainedModelSnapshot>(encoded)
        val postReloadPred = OnDeviceNeuralTrainer.predict(decoded, prototypes[1])
        assertEquals("keys", postReloadPred.topPrediction?.classId)
    }

    @Test
    fun `Deep MLP with SGD Momentum and continual fine-tuning converges cleanly`() = runTest {
        val backbone = BackboneType.MOBILENET_V3_LARGE // 1280-dim
        val (_, samples) = generateSyntheticClusterSamples(
            numClasses = 4,
            samplesPerClass = 6,
            dim = backbone.embeddingDim,
            seed = 999
        )

        val initialModel = OnDeviceNeuralTrainer.train(
            workspaceId = "ws_deep",
            backbone = backbone,
            classIds = listOf("a", "b", "c", "d"),
            classNames = listOf("A", "B", "C", "D"),
            classColors = listOf(1L, 2L, 3L, 4L),
            samples = samples,
            hyperparams = TrainingHyperparams(
                architecture = NetworkArchitecture.DEEP_MLP_256_128,
                optimizer = OptimizerType.SGD_MOMENTUM,
                epochs = 25,
                learningRate = 0.002f
            )
        )

        val fineTunedModel = OnDeviceNeuralTrainer.train(
            workspaceId = "ws_deep",
            backbone = backbone,
            classIds = listOf("a", "b", "c", "d"),
            classNames = listOf("A", "B", "C", "D"),
            classColors = listOf(1L, 2L, 3L, 4L),
            samples = samples,
            hyperparams = initialModel.hyperparams.copy(epochs = 15, learningRate = 0.001f),
            initialSnapshot = initialModel
        )

        assertTrue(fineTunedModel.finalTrainAccuracy >= 0.95f)
        assertEquals(
            OnDeviceNeuralTrainer.countParameters(1280, listOf(256, 128), 4),
            fineTunedModel.trainableParameters
        )
    }
}
