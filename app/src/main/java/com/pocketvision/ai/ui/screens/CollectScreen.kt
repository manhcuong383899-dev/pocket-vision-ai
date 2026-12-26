package com.pocketvision.ai.ui.screens

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.filled.Bolt
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.pocketvision.ai.data.VisionClass
import com.pocketvision.ai.data.VisionSampleMeta
import com.pocketvision.ai.ui.StudioUiState
import com.pocketvision.ai.ui.components.CameraPreviewBox
import com.pocketvision.ai.ui.theme.AccentAmber
import com.pocketvision.ai.ui.theme.AccentCyan
import com.pocketvision.ai.ui.theme.AccentEmerald
import com.pocketvision.ai.ui.theme.AccentRose
import com.pocketvision.ai.ui.theme.BgCard
import com.pocketvision.ai.ui.theme.BgCardElevated
import com.pocketvision.ai.ui.theme.TextSecondary
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.atomic.AtomicReference

@Composable
fun CollectScreen(
    uiState: StudioUiState,
    hasCameraPermission: Boolean,
    onRequestCameraPermission: () -> Unit,
    onToggleLens: () -> Unit,
    onSelectClass: (String) -> Unit,
    onAddClass: (String) -> Unit,
    onRenameClass: (String, String) -> Unit,
    onDeleteClass: (String) -> Unit,
    onCaptureSingle: (Bitmap) -> Unit,
    onBurstFrame: (() -> Bitmap) -> Unit,
    onSetBurstMode: (Boolean) -> Unit,
    onImportGallery: (List<Uri>) -> Unit,
    onDeleteSample: (String, VisionSampleMeta) -> Unit,
    resolveSampleFile: (VisionSampleMeta) -> File?,
    onGoToTrain: () -> Unit
) {
    val workspace = uiState.activeWorkspace ?: return
    val selectedClass = workspace.classes.find { it.id == uiState.selectedClassId }
        ?: workspace.classes.firstOrNull()
    val latestBitmapHolder = remember { AtomicReference<Bitmap?>(null) }

    var showAddClassDialog by remember { mutableStateOf(false) }
    var renameTarget by remember { mutableStateOf<VisionClass?>(null) }

    val galleryLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickMultipleVisualMedia(maxItems = 30)
    ) { uris ->
        if (uris.isNotEmpty()) {
            onImportGallery(uris)
        }
    }

    val activeColor = selectedClass?.let { Color(it.colorArgb) } ?: AccentCyan

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 10.dp)
    ) {
        // 1. Camera Viewfinder or Permission Card
        if (hasCameraPermission) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(275.dp)
            ) {
                CameraPreviewBox(
                    useFrontCamera = uiState.useFrontCamera,
                    onToggleLens = onToggleLens,
                    latestBitmapHolder = latestBitmapHolder,
                    onStreamFrame = { frameProvider -> onBurstFrame(frameProvider) },
                    reticleColor = if (uiState.isBurstMode) AccentAmber else activeColor,
                    modifier = Modifier.fillMaxSize()
                )

                // Top-left active class pill overlay
                if (selectedClass != null) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier
                            .align(Alignment.TopStart)
                            .padding(10.dp)
                            .background(Color.Black.copy(alpha = 0.65f), RoundedCornerShape(50))
                            .padding(horizontal = 12.dp, vertical = 6.dp)
                    ) {
                        Box(
                            modifier = Modifier
                                .size(10.dp)
                                .background(activeColor, CircleShape)
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(
                            text = "${selectedClass.name} (${selectedClass.samples.size} ảnh)",
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.Bold,
                            color = Color.White
                        )
                    }
                }

                if (uiState.isBurstMode) {
                    Text(
                        text = "● ĐANG CHỤP LIÊN THANH — Xoay nhẹ vật thể quanh các góc",
                        style = MaterialTheme.typography.labelSmall,
                        color = Color.Black,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier
                            .align(Alignment.BottomCenter)
                            .padding(bottom = 10.dp)
                            .background(AccentAmber, RoundedCornerShape(50))
                            .padding(horizontal = 12.dp, vertical = 5.dp)
                    )
                }
            }
        } else {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(20.dp))
                    .background(BgCard)
                    .padding(20.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Icon(
                    imageVector = Icons.Default.CameraAlt,
                    contentDescription = null,
                    tint = AccentCyan,
                    modifier = Modifier.size(40.dp)
                )
                Spacer(modifier = Modifier.height(8.dp))
                Text(
                    text = "Cấp quyền Camera để chụp mẫu trực tiếp",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold
                )
                Spacer(modifier = Modifier.height(4.dp))
                Text(
                    text = "Mọi ảnh chụp được xử lý & lưu cục bộ 100% trên điện thoại của bạn. Bạn cũng có thể nạp ảnh từ Thư viện mà không cần bật Camera.",
                    style = MaterialTheme.typography.bodySmall,
                    color = TextSecondary
                )
                Spacer(modifier = Modifier.height(12.dp))
                Button(onClick = onRequestCameraPermission) {
                    Text("Cho phép Camera")
                }
            }
        }

        Spacer(modifier = Modifier.height(12.dp))

        // 2. Capture & Gallery Controls Bar
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            FilledTonalButton(
                onClick = {
                    galleryLauncher.launch(
                        PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                    )
                },
                modifier = Modifier.weight(1f),
                contentPadding = PaddingValues(vertical = 12.dp, horizontal = 10.dp)
            ) {
                Icon(Icons.Default.PhotoLibrary, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(modifier = Modifier.width(6.dp))
                Text("Thư viện", style = MaterialTheme.typography.labelLarge)
            }

            Button(
                onClick = {
                    if (uiState.isBurstMode) {
                        onSetBurstMode(false)
                    } else {
                        latestBitmapHolder.get()?.let { onCaptureSingle(it) }
                    }
                },
                enabled = hasCameraPermission && !uiState.isCapturing,
                colors = ButtonDefaults.buttonColors(containerColor = activeColor),
                modifier = Modifier.weight(1.3f),
                contentPadding = PaddingValues(vertical = 13.dp)
            ) {
                Icon(
                    Icons.Default.CameraAlt,
                    contentDescription = null,
                    tint = Color(0xFF041322),
                    modifier = Modifier.size(20.dp)
                )
                Spacer(modifier = Modifier.width(6.dp))
                Text(
                    text = "Chụp mẫu",
                    color = Color(0xFF041322),
                    fontWeight = FontWeight.Bold
                )
            }

            OutlinedButton(
                onClick = { onSetBurstMode(!uiState.isBurstMode) },
                enabled = hasCameraPermission,
                colors = ButtonDefaults.outlinedButtonColors(
                    containerColor = if (uiState.isBurstMode) AccentAmber.copy(alpha = 0.2f) else Color.Transparent,
                    contentColor = if (uiState.isBurstMode) AccentAmber else AccentCyan
                ),
                modifier = Modifier.weight(1f),
                contentPadding = PaddingValues(vertical = 12.dp, horizontal = 8.dp)
            ) {
                Icon(Icons.Default.Bolt, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(modifier = Modifier.width(4.dp))
                Text(if (uiState.isBurstMode) "Dừng" else "Liên thanh")
            }
        }

        Spacer(modifier = Modifier.height(16.dp))

        // 3. Classes Selector Strip
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = "Các nhãn vật thể cần dạy AI (${workspace.classes.size})",
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.Bold
            )
            TextButton(onClick = { showAddClassDialog = true }) {
                Icon(Icons.Default.Add, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(modifier = Modifier.width(4.dp))
                Text("Thêm nhãn mới")
            }
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            workspace.classes.forEach { visionClass ->
                val isSelected = visionClass.id == selectedClass?.id
                val cColor = Color(visionClass.colorArgb)
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier
                        .clip(RoundedCornerShape(12.dp))
                        .background(if (isSelected) cColor.copy(alpha = 0.20f) else BgCard)
                        .border(
                            width = if (isSelected) 1.8.dp else 1.dp,
                            color = if (isSelected) cColor else Color.White.copy(alpha = 0.08f),
                            shape = RoundedCornerShape(12.dp)
                        )
                        .clickable { onSelectClass(visionClass.id) }
                        .padding(horizontal = 12.dp, vertical = 9.dp)
                ) {
                    Box(
                        modifier = Modifier
                            .size(10.dp)
                            .background(cColor, CircleShape)
                    )
                    Spacer(modifier = Modifier.width(8.dp))
                    Text(
                        text = visionClass.name,
                        fontWeight = if (isSelected) FontWeight.Bold else FontWeight.Medium,
                        style = MaterialTheme.typography.bodyMedium
                    )
                    Spacer(modifier = Modifier.width(6.dp))
                    Text(
                        text = "${visionClass.samples.size}",
                        style = MaterialTheme.typography.labelSmall,
                        color = if (visionClass.samples.size >= 5) AccentEmerald else TextSecondary,
                        modifier = Modifier
                            .background(BgCardElevated, RoundedCornerShape(6.dp))
                            .padding(horizontal = 6.dp, vertical = 2.dp)
                    )
                }
            }
        }

        Spacer(modifier = Modifier.height(12.dp))

        // 4. Active Class Detail & Thumbnail Strip
        if (selectedClass != null) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(16.dp))
                    .background(BgCard)
                    .padding(14.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = selectedClass.name,
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold
                        )
                        Text(
                            text = "Mẹo: Nhờ AI đã có kiến thức nền MobileNetV3, bạn chỉ cần 5–15 ảnh ở các góc khác nhau cho mỗi nhãn!",
                            style = MaterialTheme.typography.bodySmall,
                            color = TextSecondary
                        )
                    }
                    Row {
                        IconButton(onClick = { renameTarget = selectedClass }) {
                            Icon(Icons.Default.Edit, contentDescription = "Đổi tên nhãn", tint = AccentCyan)
                        }
                        IconButton(onClick = { onDeleteClass(selectedClass.id) }) {
                            Icon(Icons.Default.DeleteOutline, contentDescription = "Xóa nhãn", tint = AccentRose)
                        }
                    }
                }

                Spacer(modifier = Modifier.height(10.dp))

                if (selectedClass.samples.isEmpty()) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(74.dp)
                            .clip(RoundedCornerShape(12.dp))
                            .background(BgCardElevated),
                        contentAlignment = Alignment.Center
                    ) {
                        Text(
                            text = "Chưa có ảnh nào cho '${selectedClass.name}'. Bấm Chụp mẫu hoặc chọn từ Thư viện!",
                            style = MaterialTheme.typography.bodySmall,
                            color = TextSecondary
                        )
                    }
                } else {
                    LazyRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        items(selectedClass.samples.asReversed(), key = { it.id }) { sample ->
                            SampleThumbnailItem(
                                file = resolveSampleFile(sample),
                                onDelete = { onDeleteSample(selectedClass.id, sample) }
                            )
                        }
                    }
                }
            }
        }

        // 5. Quick Readiness Banner -> Go to Train
        val readyToTrain = workspace.classes.size >= 2 && workspace.classes.all { it.samples.isNotEmpty() }
        val totalPhotos = workspace.classes.sumOf { it.samples.size }
        if (readyToTrain) {
            Spacer(modifier = Modifier.height(14.dp))
            Button(
                onClick = onGoToTrain,
                colors = ButtonDefaults.buttonColors(containerColor = AccentEmerald),
                modifier = Modifier.fillMaxWidth(),
                contentPadding = PaddingValues(vertical = 14.dp)
            ) {
                Text(
                    text = "Đã có $totalPhotos ảnh mẫu → Chuyển sang Huấn luyện AI ngay",
                    color = Color(0xFF032015),
                    fontWeight = FontWeight.Bold
                )
            }
        }

        Spacer(modifier = Modifier.height(20.dp))
    }

    if (showAddClassDialog) {
        ClassNameDialog(
            title = "Thêm nhãn vật thể mới",
            initialValue = "",
            placeholder = "Ví dụ: Cốc cà phê, Chìa khóa, Tai nghe...",
            onDismiss = { showAddClassDialog = false },
            onConfirm = {
                onAddClass(it)
                showAddClassDialog = false
            }
        )
    }

    renameTarget?.let { target ->
        ClassNameDialog(
            title = "Đổi tên nhãn",
            initialValue = target.name,
            placeholder = "Nhập tên nhãn mới",
            onDismiss = { renameTarget = null },
            onConfirm = {
                onRenameClass(target.id, it)
                renameTarget = null
            }
        )
    }
}

@Composable
private fun SampleThumbnailItem(
    file: File?,
    onDelete: () -> Unit
) {
    val bitmap by produceState<Bitmap?>(initialValue = null, key1 = file?.absolutePath) {
        value = withContext(Dispatchers.IO) {
            if (file != null && file.exists()) {
                BitmapFactory.decodeFile(file.absolutePath)
            } else {
                null
            }
        }
    }

    Box(
        modifier = Modifier
            .size(72.dp)
            .clip(RoundedCornerShape(12.dp))
            .background(BgCardElevated)
    ) {
        bitmap?.let { bmp ->
            Image(
                bitmap = bmp.asImageBitmap(),
                contentDescription = null,
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize()
            )
        }
        Box(
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(3.dp)
                .size(20.dp)
                .background(Color.Black.copy(alpha = 0.65f), CircleShape)
                .clickable(onClick = onDelete),
            contentAlignment = Alignment.Center
        ) {
            Icon(
                imageVector = Icons.Default.Close,
                contentDescription = "Xóa ảnh",
                tint = Color.White,
                modifier = Modifier.size(13.dp)
            )
        }
    }
}

@Composable
private fun ClassNameDialog(
    title: String,
    initialValue: String,
    placeholder: String,
    onDismiss: () -> Unit,
    onConfirm: (String) -> Unit
) {
    var text by remember(initialValue) { mutableStateOf(initialValue) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(title, fontWeight = FontWeight.Bold) },
        text = {
            OutlinedTextField(
                value = text,
                onValueChange = { text = it },
                placeholder = { Text(placeholder) },
                singleLine = true,
                modifier = Modifier.fillMaxWidth()
            )
        },
        confirmButton = {
            Button(onClick = { onConfirm(text) }) {
                Text("Lưu")
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text("Hủy")
            }
        }
    )
}
