package com.pocketvision.ai.ml

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.Matrix
import android.graphics.Paint
import android.net.Uri
import androidx.camera.core.ImageProxy
import androidx.exifinterface.media.ExifInterface
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.min

/**
 * Thread-safe offline LiteRT (TensorFlow Lite) Vision Engine.
 *
 * Provides two layers of pre-bundled offline foundational knowledge:
 * 1. Semantic Feature Backbones (MobileNetV3-Small 1024D & MobileNetV3-Large 1280D)
 *    pretrained on 1.2M+ ImageNet photos for Transfer Learning custom objects in seconds.
 * 2. Base Knowledge 1,000-Object Classifier (EfficientNet-Lite0 INT8) ready out-of-the-box
 *    before the user even captures a single training photo.
 */
class FeatureExtractor(private val context: Context) : Closeable {

    private val lock = Any()
    private val interpreters = mutableMapOf<BackboneType, Interpreter>()
    private var baseClassifierInterpreter: Interpreter? = null
    private var baseLabels: List<String>? = null

    private fun getOrCreateBackbone(backbone: BackboneType): Interpreter {
        return interpreters.getOrPut(backbone) {
            val buffer = loadMappedAsset(backbone.assetPath)
            val options = Interpreter.Options().apply {
                setNumThreads(4)
                setUseXNNPACK(true)
            }
            Interpreter(buffer, options)
        }
    }

    private fun getOrCreateBaseClassifier(): Pair<Interpreter, List<String>> {
        val interp = baseClassifierInterpreter ?: run {
            val buffer = loadMappedAsset("models/base_imagenet_1000.tflite")
            val options = Interpreter.Options().apply {
                setNumThreads(4)
                setUseXNNPACK(true)
            }
            Interpreter(buffer, options).also { baseClassifierInterpreter = it }
        }
        val labels = baseLabels ?: run {
            context.assets.open("models/imagenet_labels.txt")
                .bufferedReader()
                .useLines { lines -> lines.map { it.trim() }.filter { it.isNotEmpty() }.toList() }
                .also { baseLabels = it }
        }
        return interp to labels
    }

    private fun loadMappedAsset(assetPath: String): MappedByteBuffer {
        context.assets.openFd(assetPath).use { afd ->
            FileInputStream(afd.fileDescriptor).channel.use { channel ->
                return channel.map(
                    FileChannel.MapMode.READ_ONLY,
                    afd.startOffset,
                    afd.declaredLength
                )
            }
        }
    }

    /**
     * Extracts a single primary feature vector (and returns elapsed ms).
     */
    fun extractSingle(bitmap: Bitmap, backbone: BackboneType): Pair<FloatArray, Long> {
        val t0 = System.nanoTime()
        val square224 = centerCropAndResize(bitmap, backbone.inputSize)
        val vec = runBackbone(square224, backbone)
        val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
        return vec to elapsedMs
    }

    /**
     * Extracts 3 diverse views (Primary + Horizontal Mirror + Inner 86% Zoom/Contrast)
     * for robust on-device data augmentation from small photo counts.
     */
    fun extractAugmentedViews(bitmap: Bitmap, backbone: BackboneType): Pair<Bitmap, List<FloatArray>> {
        val size = backbone.inputSize
        val primarySquare = centerCropAndResize(bitmap, size)
        val flippedSquare = flipHorizontal(primarySquare)
        val zoomedContrastSquare = innerCropWithContrast(primarySquare, size, cropRatio = 0.86f, contrast = 1.08f)

        val v1 = runBackbone(primarySquare, backbone)
        val v2 = runBackbone(flippedSquare, backbone)
        val v3 = runBackbone(zoomedContrastSquare, backbone)

        return primarySquare to listOf(v1, v2, v3)
    }

    /**
     * Classifies an image immediately using the built-in 1,000-class ImageNet Base Knowledge model.
     */
    fun classifyBaseKnowledge(bitmap: Bitmap, topK: Int = 5): InferenceResult {
        val t0 = System.nanoTime()
        val square224 = centerCropAndResize(bitmap, 224)

        val inputBuffer = ByteBuffer.allocateDirect(1 * 224 * 224 * 3).apply {
            order(ByteOrder.nativeOrder())
        }
        val pixels = IntArray(224 * 224)
        square224.getPixels(pixels, 0, 224, 0, 0, 224, 224)
        for (px in pixels) {
            inputBuffer.put(((px shr 16) and 0xFF).toByte())
            inputBuffer.put(((px shr 8) and 0xFF).toByte())
            inputBuffer.put((px and 0xFF).toByte())
        }
        inputBuffer.rewind()

        val rawScores = Array(1) { ByteArray(1000) }
        val labels: List<String>
        synchronized(lock) {
            val (interp, loadedLabels) = getOrCreateBaseClassifier()
            labels = loadedLabels
            interp.run(inputBuffer, rawScores)
        }

        // Output tensor quantization: UINT8 with scale = 1/256 (0.00390625), zero_point = 0
        val probs = FloatArray(1000) { idx ->
            (rawScores[0][idx].toInt() and 0xFF) / 256f
        }

        val topIndices = probs.indices
            .sortedByDescending { probs[it] }
            .take(topK)

        val palette = listOf(0xFF38BDF8, 0xFF10B981, 0xFFA78BFA, 0xFFF59E0B, 0xFFF43F5E)
        val predictions = topIndices.mapIndexed { rank, idx ->
            val rawLabel = labels.getOrElse(idx) { "Class #$idx" }
            ClassPrediction(
                classId = "imagenet_$idx",
                className = rawLabel.replaceFirstChar { it.uppercase() },
                colorArgb = palette[rank % palette.size],
                probability = probs[idx],
                cosineSimilarity = probs[idx]
            )
        }

        val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
        val top = predictions.firstOrNull()
        val uncertain = top == null || top.probability < 0.20f
        return InferenceResult(
            predictions = predictions,
            topPrediction = top,
            isUncertain = uncertain,
            uncertaintyReason = if (uncertain) "Độ tin cậy kiến thức nền thấp (<20%)" else null,
            inferenceTimeMs = elapsedMs
        )
    }

    private fun runBackbone(square224: Bitmap, backbone: BackboneType): FloatArray {
        val size = backbone.inputSize
        val inputBuffer = ByteBuffer.allocateDirect(4 * size * size * 3).apply {
            order(ByteOrder.nativeOrder())
        }
        val pixels = IntArray(size * size)
        square224.getPixels(pixels, 0, size, 0, 0, size, size)

        // MobileNetV3 expects RGB FLOAT32 normalized to [0.0f, 1.0f]
        val inv255 = 1f / 255f
        for (px in pixels) {
            val r = ((px shr 16) and 0xFF) * inv255
            val g = ((px shr 8) and 0xFF) * inv255
            val b = (px and 0xFF) * inv255
            inputBuffer.putFloat(r)
            inputBuffer.putFloat(g)
            inputBuffer.putFloat(b)
        }
        inputBuffer.rewind()

        val output = Array(1) { FloatArray(backbone.embeddingDim) }
        synchronized(lock) {
            val interpreter = getOrCreateBackbone(backbone)
            interpreter.run(inputBuffer, output)
        }
        return output[0]
    }

    override fun close() {
        synchronized(lock) {
            interpreters.values.forEach { runCatching { it.close() } }
            interpreters.clear()
            runCatching { baseClassifierInterpreter?.close() }
            baseClassifierInterpreter = null
        }
    }

    companion object {
        fun centerCropAndResize(src: Bitmap, targetSize: Int): Bitmap {
            val edge = min(src.width, src.height)
            val xOffset = (src.width - edge) / 2
            val yOffset = (src.height - edge) / 2
            val cropped = Bitmap.createBitmap(src, xOffset, yOffset, edge, edge)
            return if (edge == targetSize && cropped.config == Bitmap.Config.ARGB_8888) {
                cropped
            } else {
                Bitmap.createScaledBitmap(cropped, targetSize, targetSize, true)
            }
        }

        private fun flipHorizontal(src: Bitmap): Bitmap {
            val matrix = Matrix().apply { preScale(-1f, 1f) }
            return Bitmap.createBitmap(src, 0, 0, src.width, src.height, matrix, true)
        }

        private fun innerCropWithContrast(
            src: Bitmap,
            targetSize: Int,
            cropRatio: Float,
            contrast: Float
        ): Bitmap {
            val subEdge = (src.width * cropRatio).toInt().coerceAtLeast(32)
            val offset = (src.width - subEdge) / 2
            val sub = Bitmap.createBitmap(src, offset, offset, subEdge, subEdge)
            val scaled = Bitmap.createScaledBitmap(sub, targetSize, targetSize, true)

            val out = Bitmap.createBitmap(targetSize, targetSize, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(out)
            val translate = (-0.5f * contrast + 0.5f) * 255f
            val cm = ColorMatrix(
                floatArrayOf(
                    contrast, 0f, 0f, 0f, translate,
                    0f, contrast, 0f, 0f, translate,
                    0f, 0f, contrast, 0f, translate,
                    0f, 0f, 0f, 1f, 0f
                )
            )
            val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                colorFilter = ColorMatrixColorFilter(cm)
            }
            canvas.drawBitmap(scaled, 0f, 0f, paint)
            return out
        }

        /**
         * Converts CameraX ImageProxy to an upright ARGB_8888 Bitmap respecting sensor rotation.
         */
        fun imageProxyToUprightBitmap(imageProxy: ImageProxy, mirrorHorizontally: Boolean = false): Bitmap {
            val rawBitmap = imageProxy.toBitmap()
            val rotation = imageProxy.imageInfo.rotationDegrees
            if (rotation == 0 && !mirrorHorizontally) {
                return rawBitmap
            }
            val matrix = Matrix().apply {
                if (rotation != 0) {
                    postRotate(rotation.toFloat())
                }
                if (mirrorHorizontally) {
                    postScale(-1f, 1f)
                }
            }
            return Bitmap.createBitmap(
                rawBitmap,
                0,
                0,
                rawBitmap.width,
                rawBitmap.height,
                matrix,
                true
            )
        }

        /**
         * Decodes a gallery URI safely with downsampling and EXIF orientation correction.
         */
        fun decodeUriUpright(context: Context, uri: Uri, maxDim: Int = 1024): Bitmap? {
            val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            context.contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, boundsOpts)
            }
            if (boundsOpts.outWidth <= 0 || boundsOpts.outHeight <= 0) return null

            var sampleSize = 1
            while (boundsOpts.outWidth / sampleSize > maxDim || boundsOpts.outHeight / sampleSize > maxDim) {
                sampleSize *= 2
            }

            val decodeOpts = BitmapFactory.Options().apply {
                inSampleSize = sampleSize
                inPreferredConfig = Bitmap.Config.ARGB_8888
            }
            val decoded = context.contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, decodeOpts)
            } ?: return null

            val rotation = context.contentResolver.openInputStream(uri)?.use { stream ->
                val exif = ExifInterface(stream)
                when (exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)) {
                    ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                    ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                    ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                    else -> 0f
                }
            } ?: 0f

            if (rotation == 0f) return decoded
            val matrix = Matrix().apply { postRotate(rotation) }
            return Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, matrix, true)
        }
    }
}
