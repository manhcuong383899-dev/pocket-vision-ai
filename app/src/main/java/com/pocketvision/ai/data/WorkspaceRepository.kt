package com.pocketvision.ai.data

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import com.pocketvision.ai.ml.BackboneType
import com.pocketvision.ai.ml.TrainedModelSnapshot
import com.pocketvision.ai.ml.TrainingHyperparams
import com.pocketvision.ai.ml.TrainingSampleVector
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.util.UUID

@Serializable
data class VisionSampleMeta(
    val id: String,
    val classId: String,
    val imageFileName: String,
    val embeddingFileName: String,
    val createdAtMs: Long
)

@Serializable
data class VisionClass(
    val id: String,
    val name: String,
    val colorArgb: Long,
    val samples: List<VisionSampleMeta> = emptyList()
)

@Serializable
data class AiWorkspace(
    val id: String,
    val name: String,
    val backbone: BackboneType = BackboneType.MOBILENET_V3_LARGE,
    val classes: List<VisionClass> = emptyList(),
    val hyperparams: TrainingHyperparams = TrainingHyperparams(),
    val createdAtMs: Long = System.currentTimeMillis(),
    val updatedAtMs: Long = System.currentTimeMillis()
)

@Serializable
data class PortableModelPackage(
    val formatVersion: Int = 1,
    val exportedAtMs: Long = System.currentTimeMillis(),
    val workspaceName: String,
    val backbone: BackboneType,
    val classes: List<VisionClassExport>,
    val trainedModel: TrainedModelSnapshot
)

@Serializable
data class VisionClassExport(
    val id: String,
    val name: String,
    val colorArgb: Long
)

class WorkspaceRepository(private val context: Context) {

    private val json = Json {
        ignoreUnknownKeys = true
        prettyPrint = false
        encodeDefaults = true
    }

    private val exportJson = Json {
        ignoreUnknownKeys = true
        prettyPrint = true
        encodeDefaults = true
    }

    private val rootDir: File
        get() = File(context.filesDir, "workspaces").apply { mkdirs() }

    private fun workspaceDir(workspaceId: String): File =
        File(rootDir, workspaceId).apply { mkdirs() }

    private fun samplesDir(workspaceId: String): File =
        File(workspaceDir(workspaceId), "samples").apply { mkdirs() }

    private fun workspaceConfigFile(workspaceId: String): File =
        File(workspaceDir(workspaceId), "workspace.json")

    private fun trainedModelFile(workspaceId: String): File =
        File(workspaceDir(workspaceId), "trained_model.json")

    fun getSampleImageFile(workspaceId: String, sample: VisionSampleMeta): File =
        File(samplesDir(workspaceId), sample.imageFileName)

    suspend fun loadAllWorkspaces(): List<AiWorkspace> = withContext(Dispatchers.IO) {
        val dirs = rootDir.listFiles()?.filter { it.isDirectory }.orEmpty()
        val loaded = dirs.mapNotNull { dir ->
            val cfg = File(dir, "workspace.json")
            if (!cfg.exists()) return@mapNotNull null
            runCatching { json.decodeFromString<AiWorkspace>(cfg.readText()) }.getOrNull()
        }.sortedByDescending { it.updatedAtMs }

        if (loaded.isNotEmpty()) {
            loaded
        } else {
            val defaultWs = createDefaultWorkspace()
            saveWorkspace(defaultWs)
            listOf(defaultWs)
        }
    }

    fun createDefaultWorkspace(
        name: String = "Mô hình Vật thể Cá nhân",
        backbone: BackboneType = BackboneType.MOBILENET_V3_LARGE
    ): AiWorkspace {
        return AiWorkspace(
            id = UUID.randomUUID().toString().take(8),
            name = name,
            backbone = backbone,
            classes = listOf(
                VisionClass(
                    id = UUID.randomUUID().toString().take(8),
                    name = "Vật thể A",
                    colorArgb = CLASS_COLOR_PALETTE[0]
                ),
                VisionClass(
                    id = UUID.randomUUID().toString().take(8),
                    name = "Vật thể B",
                    colorArgb = CLASS_COLOR_PALETTE[1]
                )
            )
        )
    }

    suspend fun saveWorkspace(workspace: AiWorkspace) = withContext(Dispatchers.IO) {
        val updated = workspace.copy(updatedAtMs = System.currentTimeMillis())
        workspaceConfigFile(updated.id).writeText(json.encodeToString(updated))
    }

    suspend fun deleteWorkspace(workspaceId: String) = withContext(Dispatchers.IO) {
        workspaceDir(workspaceId).deleteRecursively()
    }

    suspend fun saveSample(
        workspaceId: String,
        classId: String,
        thumbnail224: Bitmap,
        embeddingViews: List<FloatArray>
    ): VisionSampleMeta = withContext(Dispatchers.IO) {
        val sampleId = UUID.randomUUID().toString().take(10)
        val imgName = "$sampleId.jpg"
        val embName = "$sampleId.emb"
        val sDir = samplesDir(workspaceId)

        FileOutputStream(File(sDir, imgName)).use { out ->
            thumbnail224.compress(Bitmap.CompressFormat.JPEG, 90, out)
        }
        writeEmbeddingsBinary(File(sDir, embName), embeddingViews)

        VisionSampleMeta(
            id = sampleId,
            classId = classId,
            imageFileName = imgName,
            embeddingFileName = embName,
            createdAtMs = System.currentTimeMillis()
        )
    }

    suspend fun deleteSampleFiles(workspaceId: String, sample: VisionSampleMeta) =
        withContext(Dispatchers.IO) {
            val sDir = samplesDir(workspaceId)
            File(sDir, sample.imageFileName).delete()
            File(sDir, sample.embeddingFileName).delete()
        }

    suspend fun deleteClassSampleFiles(workspaceId: String, visionClass: VisionClass) =
        withContext(Dispatchers.IO) {
            val sDir = samplesDir(workspaceId)
            for (sample in visionClass.samples) {
                File(sDir, sample.imageFileName).delete()
                File(sDir, sample.embeddingFileName).delete()
            }
        }

    /**
     * Loads cached feature vectors for all samples in a workspace (re-extracting from thumbnail
     * automatically if the user ever switched backbones or if cache is missing).
     */
    suspend fun loadTrainingVectors(
        workspace: AiWorkspace,
        reExtractIfNeeded: (Bitmap, BackboneType) -> List<FloatArray>
    ): List<TrainingSampleVector> = withContext(Dispatchers.IO) {
        val result = ArrayList<TrainingSampleVector>()
        val sDir = samplesDir(workspace.id)
        val expectedDim = workspace.backbone.embeddingDim

        workspace.classes.forEachIndexed { classIdx, visionClass ->
            for (sample in visionClass.samples) {
                val embFile = File(sDir, sample.embeddingFileName)
                var views = if (embFile.exists()) {
                    runCatching { readEmbeddingsBinary(embFile) }.getOrNull()
                } else {
                    null
                }

                if (views.isNullOrEmpty() || views.first().size != expectedDim) {
                    val imgFile = File(sDir, sample.imageFileName)
                    if (imgFile.exists()) {
                        val bmp = BitmapFactory.decodeFile(imgFile.absolutePath)
                        if (bmp != null) {
                            views = reExtractIfNeeded(bmp, workspace.backbone)
                            writeEmbeddingsBinary(embFile, views)
                        }
                    }
                }

                if (!views.isNullOrEmpty() && views.first().size == expectedDim) {
                    result.add(
                        TrainingSampleVector(
                            sampleId = sample.id,
                            classIndex = classIdx,
                            views = views
                        )
                    )
                }
            }
        }
        result
    }

    suspend fun saveTrainedModel(snapshot: TrainedModelSnapshot) = withContext(Dispatchers.IO) {
        trainedModelFile(snapshot.workspaceId).writeText(json.encodeToString(snapshot))
    }

    suspend fun loadTrainedModel(workspaceId: String): TrainedModelSnapshot? =
        withContext(Dispatchers.IO) {
            val file = trainedModelFile(workspaceId)
            if (!file.exists()) return@withContext null
            runCatching { json.decodeFromString<TrainedModelSnapshot>(file.readText()) }.getOrNull()
        }

    suspend fun deleteTrainedModel(workspaceId: String) = withContext(Dispatchers.IO) {
        trainedModelFile(workspaceId).delete()
    }

    /**
     * Exports a trained AI model into a portable .pvai.json file inside cacheDir/exports/
     * ready to share via Android Share Sheet or save to phone storage.
     */
    suspend fun exportPortableModel(
        workspace: AiWorkspace,
        model: TrainedModelSnapshot
    ): File = withContext(Dispatchers.IO) {
        val exportDir = File(context.cacheDir, "exports").apply { mkdirs() }
        val safeName = workspace.name
            .replace(Regex("[^\\p{L}\\p{N}_-]+"), "_")
            .trim('_')
            .ifEmpty { "pocket_vision_model" }
        val outFile = File(exportDir, "${safeName}.pvai.json")

        val pkg = PortableModelPackage(
            workspaceName = workspace.name,
            backbone = workspace.backbone,
            classes = workspace.classes.map {
                VisionClassExport(id = it.id, name = it.name, colorArgb = it.colorArgb)
            },
            trainedModel = model
        )
        outFile.writeText(exportJson.encodeToString(pkg))
        outFile
    }

    /**
     * Imports a previously exported .pvai.json model file into a new offline workspace ready for immediate Live Inference.
     */
    suspend fun importPortableModel(uri: Uri): Pair<AiWorkspace, TrainedModelSnapshot> =
        withContext(Dispatchers.IO) {
            val content = context.contentResolver.openInputStream(uri)?.use {
                it.bufferedReader().readText()
            } ?: error("Không thể đọc tệp mô hình đã chọn.")

            val pkg = json.decodeFromString<PortableModelPackage>(content)
            val newWsId = UUID.randomUUID().toString().take(8)
            val importedWs = AiWorkspace(
                id = newWsId,
                name = "${pkg.workspaceName} (Đã nhập)",
                backbone = pkg.backbone,
                classes = pkg.classes.map {
                    VisionClass(id = it.id, name = it.name, colorArgb = it.colorArgb)
                },
                hyperparams = pkg.trainedModel.hyperparams
            )
            val importedModel = pkg.trainedModel.copy(workspaceId = newWsId)
            saveWorkspace(importedWs)
            saveTrainedModel(importedModel)
            importedWs to importedModel
        }

    private fun writeEmbeddingsBinary(file: File, views: List<FloatArray>) {
        DataOutputStream(BufferedOutputStream(FileOutputStream(file))).use { out ->
            out.writeInt(views.size)
            val dim = views.firstOrNull()?.size ?: 0
            out.writeInt(dim)
            for (vec in views) {
                for (v in vec) {
                    out.writeFloat(v)
                }
            }
        }
    }

    private fun readEmbeddingsBinary(file: File): List<FloatArray> {
        DataInputStream(BufferedInputStream(FileInputStream(file))).use { input ->
            val numViews = input.readInt()
            val dim = input.readInt()
            if (numViews <= 0 || numViews > 16 || dim <= 0 || dim > 8192) {
                return emptyList()
            }
            return List(numViews) {
                FloatArray(dim) { input.readFloat() }
            }
        }
    }

    companion object {
        val CLASS_COLOR_PALETTE = listOf(
            0xFF38BDF8, // Sky Blue
            0xFF10B981, // Emerald
            0xFFA78BFA, // Violet
            0xFFF59E0B, // Amber
            0xFFF43F5E, // Rose
            0xFF2DD4BF, // Teal
            0xFFFB7185, // Pink
            0xFF818CF8  // Indigo
        )
    }
}
