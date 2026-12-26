package com.pocketvision.ai.ui

import android.app.Application
import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import androidx.core.content.FileProvider
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.pocketvision.ai.data.AiWorkspace
import com.pocketvision.ai.data.VisionClass
import com.pocketvision.ai.data.VisionSampleMeta
import com.pocketvision.ai.data.WorkspaceRepository
import com.pocketvision.ai.ml.BackboneType
import com.pocketvision.ai.ml.EpochMetrics
import com.pocketvision.ai.ml.FeatureExtractor
import com.pocketvision.ai.ml.InferenceResult
import com.pocketvision.ai.ml.OnDeviceNeuralTrainer
import com.pocketvision.ai.ml.TrainedModelSnapshot
import com.pocketvision.ai.ml.TrainingHyperparams
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean

enum class StudioTab(val title: String) {
    COLLECT("1. Thu thập"),
    TRAIN("2. Huấn luyện"),
    LIVE("3. Nhận diện")
}

enum class LiveInferenceMode(val title: String, val subtitle: String) {
    CUSTOM_TRAINED(
        title = "AI Bạn Tự Train",
        subtitle = "Nhận diện các nhãn vật thể riêng do bạn chụp & huấn luyện"
    ),
    BASE_KNOWLEDGE_1000(
        title = "Kiến thức nền (1.000 vật thể)",
        subtitle = "Nhận diện 1.000 vật thể phổ biến có sẵn ngay lập tức"
    )
}

data class StudioUiState(
    val isLoading: Boolean = true,
    val selectedTab: StudioTab = StudioTab.COLLECT,
    val workspaces: List<AiWorkspace> = emptyList(),
    val activeWorkspace: AiWorkspace? = null,
    val selectedClassId: String? = null,
    val trainedModel: TrainedModelSnapshot? = null,
    val isCapturing: Boolean = false,
    val isBurstMode: Boolean = false,
    val useFrontCamera: Boolean = false,
    val isTraining: Boolean = false,
    val liveEpochHistory: List<EpochMetrics> = emptyList(),
    val currentEpochMetrics: EpochMetrics? = null,
    val liveMode: LiveInferenceMode = LiveInferenceMode.BASE_KNOWLEDGE_1000,
    val isLivePaused: Boolean = false,
    val confidenceThreshold: Float = 0.55f,
    val latestInference: InferenceResult? = null,
    val staticTestBitmap: Bitmap? = null,
    val statusBanner: String? = null
)

class StudioViewModel(application: Application) : AndroidViewModel(application) {

    private val repo = WorkspaceRepository(application.applicationContext)
    private val extractor = FeatureExtractor(application.applicationContext)

    private val _uiState = MutableStateFlow(StudioUiState())
    val uiState: StateFlow<StudioUiState> = _uiState.asStateFlow()

    private val isAnalyzingFrame = AtomicBoolean(false)
    private val isSavingCapture = AtomicBoolean(false)
    private var trainingJob: Job? = null
    private var lastBurstCaptureMs = 0L

    init {
        loadInitialState()
    }

    private fun loadInitialState() {
        viewModelScope.launch {
            val all = repo.loadAllWorkspaces()
            val first = all.first()
            val model = repo.loadTrainedModel(first.id)
            _uiState.update {
                it.copy(
                    isLoading = false,
                    workspaces = all,
                    activeWorkspace = first,
                    selectedClassId = first.classes.firstOrNull()?.id,
                    trainedModel = model,
                    liveEpochHistory = model?.history.orEmpty(),
                    liveMode = if (model != null) {
                        LiveInferenceMode.CUSTOM_TRAINED
                    } else {
                        LiveInferenceMode.BASE_KNOWLEDGE_1000
                    }
                )
            }
        }
    }

    fun selectTab(tab: StudioTab) {
        _uiState.update { it.copy(selectedTab = tab, isBurstMode = false) }
    }

    fun clearBanner() {
        _uiState.update { it.copy(statusBanner = null) }
    }

    fun toggleCameraLens() {
        _uiState.update { it.copy(useFrontCamera = !it.useFrontCamera) }
    }

    fun selectWorkspace(workspaceId: String) {
        viewModelScope.launch {
            val ws = _uiState.value.workspaces.find { it.id == workspaceId } ?: return@launch
            val model = repo.loadTrainedModel(ws.id)
            _uiState.update {
                it.copy(
                    activeWorkspace = ws,
                    selectedClassId = ws.classes.firstOrNull()?.id,
                    trainedModel = model,
                    liveEpochHistory = model?.history.orEmpty(),
                    currentEpochMetrics = null,
                    latestInference = null,
                    staticTestBitmap = null,
                    isBurstMode = false,
                    liveMode = if (model != null) {
                        LiveInferenceMode.CUSTOM_TRAINED
                    } else {
                        LiveInferenceMode.BASE_KNOWLEDGE_1000
                    }
                )
            }
        }
    }

    fun createNewWorkspace(name: String, backbone: BackboneType) {
        val trimmed = name.trim().ifEmpty { "Mô hình AI mới" }
        viewModelScope.launch {
            val newWs = repo.createDefaultWorkspace(name = trimmed, backbone = backbone)
            repo.saveWorkspace(newWs)
            val updatedList = listOf(newWs) + _uiState.value.workspaces
            _uiState.update {
                it.copy(
                    workspaces = updatedList,
                    activeWorkspace = newWs,
                    selectedClassId = newWs.classes.firstOrNull()?.id,
                    trainedModel = null,
                    liveEpochHistory = emptyList(),
                    currentEpochMetrics = null,
                    latestInference = null,
                    staticTestBitmap = null,
                    liveMode = LiveInferenceMode.BASE_KNOWLEDGE_1000,
                    statusBanner = "Đã tạo dự án '$trimmed' (${backbone.displayName})"
                )
            }
        }
    }

    fun deleteActiveWorkspace() {
        val current = _uiState.value.activeWorkspace ?: return
        viewModelScope.launch {
            repo.deleteWorkspace(current.id)
            val remaining = repo.loadAllWorkspaces()
            val next = remaining.first()
            val model = repo.loadTrainedModel(next.id)
            _uiState.update {
                it.copy(
                    workspaces = remaining,
                    activeWorkspace = next,
                    selectedClassId = next.classes.firstOrNull()?.id,
                    trainedModel = model,
                    liveEpochHistory = model?.history.orEmpty(),
                    statusBanner = "Đã xóa dự án '${current.name}'"
                )
            }
        }
    }

    fun selectClass(classId: String) {
        _uiState.update { it.copy(selectedClassId = classId, isBurstMode = false) }
    }

    fun addClass(name: String) {
        val ws = _uiState.value.activeWorkspace ?: return
        val cleanName = name.trim().ifEmpty { "Nhãn ${ws.classes.size + 1}" }
        val color = WorkspaceRepository.CLASS_COLOR_PALETTE[
            ws.classes.size % WorkspaceRepository.CLASS_COLOR_PALETTE.size
        ]
        val newClass = VisionClass(
            id = UUID.randomUUID().toString().take(8),
            name = cleanName,
            colorArgb = color
        )
        val updatedWs = ws.copy(classes = ws.classes + newClass)
        persistWorkspaceUpdate(updatedWs, newSelectedClassId = newClass.id)
    }

    fun renameClass(classId: String, newName: String) {
        val ws = _uiState.value.activeWorkspace ?: return
        val trimmed = newName.trim()
        if (trimmed.isEmpty()) return
        val updatedWs = ws.copy(
            classes = ws.classes.map { if (it.id == classId) it.copy(name = trimmed) else it }
        )
        persistWorkspaceUpdate(updatedWs)
    }

    fun deleteClass(classId: String) {
        val ws = _uiState.value.activeWorkspace ?: return
        if (ws.classes.size <= 2) {
            _uiState.update {
                it.copy(statusBanner = "Mô hình phân loại cần giữ lại ít nhất 2 nhãn.")
            }
            return
        }
        val target = ws.classes.find { it.id == classId } ?: return
        viewModelScope.launch {
            repo.deleteClassSampleFiles(ws.id, target)
            val updatedClasses = ws.classes.filterNot { it.id == classId }
            val updatedWs = ws.copy(classes = updatedClasses)
            persistWorkspaceUpdate(
                updatedWs,
                newSelectedClassId = updatedClasses.firstOrNull()?.id
            )
        }
    }

    fun getSampleFile(sample: VisionSampleMeta): File? {
        val ws = _uiState.value.activeWorkspace ?: return null
        return repo.getSampleImageFile(ws.id, sample)
    }

    fun deleteSample(classId: String, sample: VisionSampleMeta) {
        val ws = _uiState.value.activeWorkspace ?: return
        viewModelScope.launch {
            repo.deleteSampleFiles(ws.id, sample)
            val updatedWs = ws.copy(
                classes = ws.classes.map { c ->
                    if (c.id == classId) {
                        c.copy(samples = c.samples.filterNot { it.id == sample.id })
                    } else {
                        c
                    }
                }
            )
            persistWorkspaceUpdate(updatedWs)
        }
    }

    fun setBurstMode(enabled: Boolean) {
        _uiState.update { it.copy(isBurstMode = enabled) }
    }

    /**
     * Captures a single bitmap from CameraX viewfinder and extracts 3x offline feature embeddings.
     */
    fun captureCameraSample(bitmap: Bitmap) {
        val state = _uiState.value
        val ws = state.activeWorkspace ?: return
        val classId = state.selectedClassId ?: ws.classes.firstOrNull()?.id ?: return
        if (!isSavingCapture.compareAndSet(false, true)) return

        _uiState.update { it.copy(isCapturing = true) }
        viewModelScope.launch(Dispatchers.Default) {
            try {
                val (thumb224, views) = extractor.extractAugmentedViews(bitmap, ws.backbone)
                val meta = repo.saveSample(ws.id, classId, thumb224, views)
                withContext(Dispatchers.Main) {
                    appendSamplesToClass(classId, listOf(meta))
                }
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(statusBanner = "Lỗi xử lý ảnh: ${e.localizedMessage}")
                }
            } finally {
                isSavingCapture.set(false)
                _uiState.update { it.copy(isCapturing = false) }
            }
        }
    }

    /**
     * Invoked continuously by CameraPreviewBox when Burst Mode is active (~3.5 shots/sec).
     */
    fun onCameraFrameInCollectMode(frameProvider: () -> Bitmap) {
        if (!_uiState.value.isBurstMode) return
        val now = System.currentTimeMillis()
        if (now - lastBurstCaptureMs < 280L) return
        if (isSavingCapture.get()) return
        lastBurstCaptureMs = now
        captureCameraSample(frameProvider())
    }

    /**
     * Imports multiple photos from Android Photo Picker / Gallery for the currently selected class.
     */
    fun importGallerySamples(uris: List<Uri>) {
        if (uris.isEmpty()) return
        val state = _uiState.value
        val ws = state.activeWorkspace ?: return
        val classId = state.selectedClassId ?: ws.classes.firstOrNull()?.id ?: return

        _uiState.update {
            it.copy(isCapturing = true, statusBanner = "Đang trích xuất đặc trưng ${uris.size} ảnh offline...")
        }
        viewModelScope.launch(Dispatchers.Default) {
            val savedMetas = mutableListOf<VisionSampleMeta>()
            val appCtx = getApplication<Application>().applicationContext
            for (uri in uris) {
                val bmp = FeatureExtractor.decodeUriUpright(appCtx, uri) ?: continue
                val (thumb224, views) = extractor.extractAugmentedViews(bmp, ws.backbone)
                val meta = repo.saveSample(ws.id, classId, thumb224, views)
                savedMetas.add(meta)
            }
            withContext(Dispatchers.Main) {
                appendSamplesToClass(classId, savedMetas)
                _uiState.update {
                    it.copy(
                        isCapturing = false,
                        statusBanner = "Đã thêm ${savedMetas.size} ảnh vào nhãn đã chọn!"
                    )
                }
            }
        }
    }

    private fun appendSamplesToClass(classId: String, newSamples: List<VisionSampleMeta>) {
        if (newSamples.isEmpty()) return
        val ws = _uiState.value.activeWorkspace ?: return
        val updatedWs = ws.copy(
            classes = ws.classes.map { c ->
                if (c.id == classId) c.copy(samples = c.samples + newSamples) else c
            }
        )
        persistWorkspaceUpdate(updatedWs)
    }

    fun updateBackbone(backbone: BackboneType) {
        val ws = _uiState.value.activeWorkspace ?: return
        if (ws.backbone == backbone) return
        persistWorkspaceUpdate(ws.copy(backbone = backbone))
    }

    fun updateHyperparams(transform: (TrainingHyperparams) -> TrainingHyperparams) {
        val ws = _uiState.value.activeWorkspace ?: return
        val updated = ws.copy(hyperparams = transform(ws.hyperparams))
        persistWorkspaceUpdate(updated)
    }

    /**
     * Runs genuine On-Device Multi-Layer Neural Network Backpropagation training on a background thread.
     */
    fun startTraining(warmStartFineTune: Boolean = false) {
        val state = _uiState.value
        val ws = state.activeWorkspace ?: return
        if (state.isTraining) return

        val emptyClasses = ws.classes.filter { it.samples.isEmpty() }
        if (ws.classes.size < 2) {
            _uiState.update { it.copy(statusBanner = "Hãy tạo ít nhất 2 nhãn vật thể để huấn luyện.") }
            return
        }
        if (emptyClasses.isNotEmpty()) {
            _uiState.update {
                it.copy(
                    statusBanner = "Nhãn '${emptyClasses.first().name}' chưa có ảnh nào. Hãy chụp ít nhất 2-3 ảnh cho mỗi nhãn!"
                )
            }
            return
        }

        trainingJob?.cancel()
        _uiState.update {
            it.copy(
                isTraining = true,
                isBurstMode = false,
                liveEpochHistory = emptyList(),
                currentEpochMetrics = null,
                statusBanner = null
            )
        }

        trainingJob = viewModelScope.launch(Dispatchers.Default) {
            try {
                val vectors = repo.loadTrainingVectors(ws) { bmp, backbone ->
                    extractor.extractAugmentedViews(bmp, backbone).second
                }

                val liveHistory = ArrayList<EpochMetrics>(ws.hyperparams.epochs)
                val trainedSnapshot = OnDeviceNeuralTrainer.train(
                    workspaceId = ws.id,
                    backbone = ws.backbone,
                    classIds = ws.classes.map { it.id },
                    classNames = ws.classes.map { it.name },
                    classColors = ws.classes.map { it.colorArgb },
                    samples = vectors,
                    hyperparams = ws.hyperparams,
                    initialSnapshot = if (warmStartFineTune) state.trainedModel else null,
                    seed = System.currentTimeMillis(),
                    onEpochProgress = { metrics ->
                        liveHistory.add(metrics)
                        // Emit UI updates smoothly
                        if (metrics.epoch == 1 ||
                            metrics.epoch == metrics.totalEpochs ||
                            metrics.epoch % 2 == 0
                        ) {
                            val snapshotList = liveHistory.toList()
                            _uiState.update { st ->
                                st.copy(
                                    currentEpochMetrics = metrics,
                                    liveEpochHistory = snapshotList
                                )
                            }
                        }
                    }
                )

                repo.saveTrainedModel(trainedSnapshot)

                _uiState.update {
                    it.copy(
                        isTraining = false,
                        trainedModel = trainedSnapshot,
                        liveEpochHistory = trainedSnapshot.history,
                        currentEpochMetrics = trainedSnapshot.history.lastOrNull(),
                        liveMode = LiveInferenceMode.CUSTOM_TRAINED,
                        statusBanner = "Huấn luyện hoàn tất (${trainedSnapshot.trainingDurationMs} ms) • Độ chính xác ${(trainedSnapshot.finalValAccuracy * 100).toInt()}%!"
                    )
                }
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(
                        isTraining = false,
                        statusBanner = "Không thể huấn luyện: ${e.localizedMessage}"
                    )
                }
            }
        }
    }

    fun cancelTraining() {
        trainingJob?.cancel()
        _uiState.update { it.copy(isTraining = false, statusBanner = "Đã dừng quá trình huấn luyện.") }
    }

    // --- LIVE CAMERA & STATIC IMAGE INFERENCE ---

    fun setLiveMode(mode: LiveInferenceMode) {
        _uiState.update {
            it.copy(
                liveMode = mode,
                latestInference = null,
                staticTestBitmap = null,
                isLivePaused = false
            )
        }
    }

    fun toggleLivePause() {
        _uiState.update { it.copy(isLivePaused = !it.isLivePaused) }
    }

    fun setConfidenceThreshold(threshold: Float) {
        _uiState.update { it.copy(confidenceThreshold = threshold.coerceIn(0.20f, 0.95f)) }
    }

    fun clearStaticTestPhoto() {
        _uiState.update { it.copy(staticTestBitmap = null, isLivePaused = false) }
    }

    fun analyzeLiveFrame(frameProvider: () -> Bitmap) {
        val state = _uiState.value
        if (state.selectedTab != StudioTab.LIVE || state.isLivePaused || state.staticTestBitmap != null) {
            return
        }
        if (state.liveMode == LiveInferenceMode.CUSTOM_TRAINED && state.trainedModel == null) {
            return
        }
        if (!isAnalyzingFrame.compareAndSet(false, true)) return

        val bitmap = runCatching { frameProvider() }.getOrNull() ?: run {
            isAnalyzingFrame.set(false)
            return
        }

        viewModelScope.launch(Dispatchers.Default) {
            try {
                val result = runInferenceOnBitmap(bitmap, _uiState.value)
                if (result != null) {
                    _uiState.update { it.copy(latestInference = result) }
                }
            } finally {
                isAnalyzingFrame.set(false)
            }
        }
    }

    fun testSingleGalleryPhoto(uri: Uri) {
        viewModelScope.launch(Dispatchers.Default) {
            val appCtx = getApplication<Application>().applicationContext
            val bmp = FeatureExtractor.decodeUriUpright(appCtx, uri) ?: run {
                _uiState.update { it.copy(statusBanner = "Không thể đọc ảnh đã chọn.") }
                return@launch
            }
            val result = runInferenceOnBitmap(bmp, _uiState.value)
            _uiState.update {
                it.copy(
                    staticTestBitmap = bmp,
                    isLivePaused = true,
                    latestInference = result
                )
            }
        }
    }

    private fun runInferenceOnBitmap(bitmap: Bitmap, state: StudioUiState): InferenceResult? {
        return when (state.liveMode) {
            LiveInferenceMode.BASE_KNOWLEDGE_1000 -> {
                extractor.classifyBaseKnowledge(bitmap, topK = 5)
            }

            LiveInferenceMode.CUSTOM_TRAINED -> {
                val model = state.trainedModel ?: return null
                val (vec, backboneMs) = extractor.extractSingle(bitmap, model.backbone)
                OnDeviceNeuralTrainer.predict(
                    model = model,
                    rawEmbedding = vec,
                    confidenceThreshold = state.confidenceThreshold,
                    backboneTimeMs = backboneMs
                )
            }
        }
    }

    // --- OFFLINE MODEL EXPORT & IMPORT ---

    fun exportTrainedModelShareIntent(onReady: (Intent) -> Unit) {
        val state = _uiState.value
        val ws = state.activeWorkspace ?: return
        val model = state.trainedModel ?: run {
            _uiState.update { it.copy(statusBanner = "Hãy huấn luyện mô hình trước khi xuất file.") }
            return
        }

        viewModelScope.launch {
            try {
                val file = repo.exportPortableModel(ws, model)
                val app = getApplication<Application>()
                val uri = FileProvider.getUriForFile(
                    app,
                    "${app.packageName}.fileprovider",
                    file
                )
                val shareIntent = Intent(Intent.ACTION_SEND).apply {
                    type = "application/json"
                    putExtra(Intent.EXTRA_STREAM, uri)
                    putExtra(Intent.EXTRA_SUBJECT, "Mô hình PocketVision AI - ${ws.name}")
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
                onReady(Intent.createChooser(shareIntent, "Chia sẻ / Lưu mô hình AI (.pvai.json)"))
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(statusBanner = "Lỗi xuất mô hình: ${e.localizedMessage}")
                }
            }
        }
    }

    fun importPortableModel(uri: Uri) {
        viewModelScope.launch {
            try {
                val (newWs, importedModel) = repo.importPortableModel(uri)
                val updatedList = listOf(newWs) + _uiState.value.workspaces
                _uiState.update {
                    it.copy(
                        workspaces = updatedList,
                        activeWorkspace = newWs,
                        selectedClassId = newWs.classes.firstOrNull()?.id,
                        trainedModel = importedModel,
                        liveEpochHistory = importedModel.history,
                        liveMode = LiveInferenceMode.CUSTOM_TRAINED,
                        selectedTab = StudioTab.LIVE,
                        statusBanner = "Đã nạp mô hình '${newWs.name}' thành công!"
                    )
                }
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(statusBanner = "Tệp mô hình không hợp lệ: ${e.localizedMessage}")
                }
            }
        }
    }

    private fun persistWorkspaceUpdate(
        updatedWs: AiWorkspace,
        newSelectedClassId: String? = _uiState.value.selectedClassId
    ) {
        val stamped = updatedWs.copy(updatedAtMs = System.currentTimeMillis())
        _uiState.update { st ->
            st.copy(
                activeWorkspace = stamped,
                selectedClassId = newSelectedClassId ?: stamped.classes.firstOrNull()?.id,
                workspaces = st.workspaces.map { if (it.id == stamped.id) stamped else it }
            )
        }
        viewModelScope.launch {
            repo.saveWorkspace(stamped)
        }
    }

    override fun onCleared() {
        super.onCleared()
        extractor.close()
    }
}
