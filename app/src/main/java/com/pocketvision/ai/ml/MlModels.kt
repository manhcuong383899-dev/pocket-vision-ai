package com.pocketvision.ai.ml

import kotlinx.serialization.Serializable

@Serializable
enum class BackboneType(
    val displayName: String,
    val subtitle: String,
    val assetPath: String,
    val embeddingDim: Int,
    val inputSize: Int = 224
) {
    MOBILENET_V3_SMALL(
        displayName = "MobileNetV3-Small",
        subtitle = "1024 chiều • Siêu nhanh (~8ms/khung hình)",
        assetPath = "models/mobilenet_v3_small.tflite",
        embeddingDim = 1024
    ),
    MOBILENET_V3_LARGE(
        displayName = "MobileNetV3-Large",
        subtitle = "1280 chiều • Độ chính xác cao (tối ưu RAM 8GB+)",
        assetPath = "models/mobilenet_v3_large.tflite",
        embeddingDim = 1280
    )
}

@Serializable
enum class NetworkArchitecture(
    val displayName: String,
    val description: String,
    val hiddenLayers: List<Int>
) {
    LINEAR_PROBE(
        displayName = "Linear Softmax",
        description = "1 tầng tuyến tính • Ít dữ liệu (3-8 ảnh/nhãn)",
        hiddenLayers = emptyList()
    ),
    MLP_128(
        displayName = "MLP 128 Nơ-ron",
        description = "1 tầng ẩn ReLU (128) + Dropout • Cân bằng nhất",
        hiddenLayers = listOf(128)
    ),
    MLP_256(
        displayName = "MLP 256 Nơ-ron",
        description = "1 tầng ẩn ReLU (256) + Dropout • Đặc trưng phức tạp",
        hiddenLayers = listOf(256)
    ),
    DEEP_MLP_256_128(
        displayName = "Deep MLP 256→128",
        description = "2 tầng ẩn sâu • Tốt khi có nhiều ảnh (15+ ảnh/nhãn)",
        hiddenLayers = listOf(256, 128)
    )
}

@Serializable
enum class OptimizerType(
    val displayName: String,
    val description: String
) {
    ADAMW(
        displayName = "AdamW",
        description = "Tự thích nghi tốc độ học + Weight Decay (Khuyên dùng)"
    ),
    SGD_MOMENTUM(
        displayName = "SGD + Momentum",
        description = "Gradient Descent cổ điển với quán tính 0.9"
    )
}

@Serializable
data class TrainingHyperparams(
    val architecture: NetworkArchitecture = NetworkArchitecture.MLP_128,
    val optimizer: OptimizerType = OptimizerType.ADAMW,
    val epochs: Int = 60,
    val learningRate: Float = 0.002f,
    val weightDecay: Float = 1e-4f,
    val dropoutRate: Float = 0.20f,
    val labelSmoothing: Float = 0.05f,
    val useAugmentation: Boolean = true,
    val batchSize: Int = 16
)

@Serializable
data class DenseLayerSnapshot(
    val inDim: Int,
    val outDim: Int,
    val weights: FloatArray,
    val biases: FloatArray
)

@Serializable
data class EpochMetrics(
    val epoch: Int,
    val totalEpochs: Int,
    val trainLoss: Float,
    val trainAccuracy: Float,
    val valAccuracy: Float,
    val learningRate: Float,
    val elapsedMs: Long
)

@Serializable
data class ClassTrainingReport(
    val classId: String,
    val className: String,
    val sampleCount: Int,
    val accuracy: Float
)

@Serializable
data class TrainedModelSnapshot(
    val workspaceId: String,
    val backbone: BackboneType,
    val hyperparams: TrainingHyperparams,
    val classIds: List<String>,
    val classNames: List<String>,
    val classColors: List<Long>,
    val layers: List<DenseLayerSnapshot>,
    val classCentroids: List<FloatArray>,
    val trainableParameters: Int,
    val totalSamplesUsed: Int,
    val augmentedVectorsUsed: Int,
    val finalTrainLoss: Float,
    val finalTrainAccuracy: Float,
    val finalValAccuracy: Float,
    val trainingDurationMs: Long,
    val trainedAtEpochMs: Long,
    val history: List<EpochMetrics>,
    val perClassReport: List<ClassTrainingReport>
)

data class TrainingSampleVector(
    val sampleId: String,
    val classIndex: Int,
    val views: List<FloatArray>
)

data class ClassPrediction(
    val classId: String,
    val className: String,
    val colorArgb: Long,
    val probability: Float,
    val cosineSimilarity: Float
)

data class InferenceResult(
    val predictions: List<ClassPrediction>,
    val topPrediction: ClassPrediction?,
    val isUncertain: Boolean,
    val uncertaintyReason: String?,
    val inferenceTimeMs: Long
)
