package com.pocketvision.ai.ui.screens

import android.graphics.Bitmap
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Pause
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Videocam
import androidx.compose.material.icons.filled.WarningAmber
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.pocketvision.ai.ui.LiveInferenceMode
import com.pocketvision.ai.ui.StudioUiState
import com.pocketvision.ai.ui.components.CameraPreviewBox
import com.pocketvision.ai.ui.theme.AccentAmber
import com.pocketvision.ai.ui.theme.AccentCyan
import com.pocketvision.ai.ui.theme.AccentEmerald
import com.pocketvision.ai.ui.theme.AccentViolet
import com.pocketvision.ai.ui.theme.BgCard
import com.pocketvision.ai.ui.theme.BgCardElevated
import com.pocketvision.ai.ui.theme.TextSecondary
import java.util.concurrent.atomic.AtomicReference

@Composable
fun LiveDetectScreen(
    uiState: StudioUiState,
    hasCameraPermission: Boolean,
    onRequestCameraPermission: () -> Unit,
    onToggleLens: () -> Unit,
    onSetLiveMode: (LiveInferenceMode) -> Unit,
    onTogglePause: () -> Unit,
    onClearStaticPhoto: () -> Unit,
    onPickTestPhoto: (Uri) -> Unit,
    onAnalyzeFrame: (() -> Bitmap) -> Unit,
    onSetConfidenceThreshold: (Float) -> Unit,
    onGoToTrain: () -> Unit
) {
    val latestBitmapHolder = remember { AtomicReference<Bitmap?>(null) }

    val photoTestLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) {
            onPickTestPhoto(uri)
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // 1. Segmented Switcher: Custom Trained AI vs Built-in 1,000-Object Base Knowledge
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(14.dp))
                .background(BgCard)
                .padding(4.dp),
            horizontalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            LiveInferenceMode.entries.forEach { mode ->
                val selected = uiState.liveMode == mode
                val accent = if (mode == LiveInferenceMode.CUSTOM_TRAINED) AccentEmerald else AccentViolet
                Box(
                    contentAlignment = Alignment.Center,
                    modifier = Modifier
                        .weight(1f)
                        .clip(RoundedCornerShape(10.dp))
                        .background(if (selected) accent.copy(alpha = 0.22f) else Color.Transparent)
                        .border(
                            width = if (selected) 1.2.dp else 0.dp,
                            color = if (selected) accent else Color.Transparent,
                            shape = RoundedCornerShape(10.dp)
                        )
                        .clickable { onSetLiveMode(mode) }
                        .padding(vertical = 10.dp, horizontal = 6.dp)
                ) {
                    Text(
                        text = mode.title,
                        style = MaterialTheme.typography.labelMedium,
                        fontWeight = if (selected) FontWeight.Bold else FontWeight.Medium,
                        color = if (selected) accent else TextSecondary
                    )
                }
            }
        }

        Text(
            text = uiState.liveMode.subtitle,
            style = MaterialTheme.typography.bodySmall,
            color = TextSecondary
        )

        // 2. If user selected Custom Trained AI but hasn't trained yet, prompt cleanly
        if (uiState.liveMode == LiveInferenceMode.CUSTOM_TRAINED && uiState.trainedModel == null) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(18.dp))
                    .background(BgCard)
                    .padding(20.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Text(
                    text = "Dự án này chưa được bấm Huấn luyện",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold
                )
                Spacer(modifier = Modifier.height(6.dp))
                Text(
                    text = "Bạn có thể chuyển sang tab 'Kiến thức nền (1.000 vật thể)' ở trên để test nhận diện AI có sẵn ngay lập tức, hoặc sang tab Huấn luyện để dạy AI vật thể riêng của bạn!",
                    style = MaterialTheme.typography.bodySmall,
                    color = TextSecondary
                )
                Spacer(modifier = Modifier.height(14.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    Button(onClick = onGoToTrain) {
                        Text("Đi tới Huấn luyện")
                    }
                    OutlinedButton(
                        onClick = { onSetLiveMode(LiveInferenceMode.BASE_KNOWLEDGE_1000) }
                    ) {
                        Text("Dùng Kiến thức nền")
                    }
                }
            }
            return@Column
        }

        // 3. Live Camera Viewfinder OR Static Tested Image
        val topResult = uiState.latestInference
        val hudColor = when {
            topResult == null -> AccentCyan
            topResult.isUncertain -> AccentAmber
            else -> AccentEmerald
        }

        if (uiState.staticTestBitmap != null) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(270.dp)
                    .clip(RoundedCornerShape(20.dp))
                    .background(Color.Black)
            ) {
                Image(
                    bitmap = uiState.staticTestBitmap.asImageBitmap(),
                    contentDescription = "Ảnh kiểm thử",
                    contentScale = ContentScale.Fit,
                    modifier = Modifier.fillMaxSize()
                )
                Text(
                    text = "ẢNH TĨNH TỪ THƯ VIỆN",
                    style = MaterialTheme.typography.labelSmall,
                    color = Color.White,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(10.dp)
                        .background(Color.Black.copy(alpha = 0.65f), RoundedCornerShape(50))
                        .padding(horizontal = 10.dp, vertical = 4.dp)
                )
            }
        } else if (hasCameraPermission) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(270.dp)
            ) {
                CameraPreviewBox(
                    useFrontCamera = uiState.useFrontCamera,
                    onToggleLens = onToggleLens,
                    latestBitmapHolder = latestBitmapHolder,
                    onStreamFrame = { frameProvider -> onAnalyzeFrame(frameProvider) },
                    reticleColor = hudColor,
                    modifier = Modifier.fillMaxSize()
                )

                // Latency & Offline HUD Pill
                val msText = topResult?.let { "${it.inferenceTimeMs} ms" } ?: "..."
                Text(
                    text = "100% OFFLINE • $msText",
                    style = MaterialTheme.typography.labelSmall,
                    color = AccentEmerald,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(10.dp)
                        .background(Color.Black.copy(alpha = 0.68f), RoundedCornerShape(50))
                        .padding(horizontal = 10.dp, vertical = 5.dp)
                )
            }
        } else {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(18.dp))
                    .background(BgCard)
                    .padding(18.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Text(
                    text = "Cấp quyền Camera để nhận diện Live thời gian thực",
                    fontWeight = FontWeight.Bold
                )
                Spacer(modifier = Modifier.height(8.dp))
                Button(onClick = onRequestCameraPermission) {
                    Text("Bật Camera")
                }
            }
        }

        // 4. Action Controls (Pause/Resume Live or Test Static Photo)
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            if (uiState.staticTestBitmap != null) {
                Button(
                    onClick = onClearStaticPhoto,
                    modifier = Modifier.weight(1f),
                    contentPadding = PaddingValues(vertical = 11.dp)
                ) {
                    Icon(Icons.Default.Videocam, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(modifier = Modifier.width(6.dp))
                    Text("Quay lại Camera Live")
                }
            } else {
                OutlinedButton(
                    onClick = onTogglePause,
                    enabled = hasCameraPermission,
                    modifier = Modifier.weight(1f),
                    contentPadding = PaddingValues(vertical = 11.dp)
                ) {
                    Icon(
                        if (uiState.isLivePaused) Icons.Default.PlayArrow else Icons.Default.Pause,
                        contentDescription = null,
                        modifier = Modifier.size(18.dp)
                    )
                    Spacer(modifier = Modifier.width(6.dp))
                    Text(if (uiState.isLivePaused) "Tiếp tục Live" else "Đóng băng khung")
                }
            }

            FilledTonalButton(
                onClick = {
                    photoTestLauncher.launch(
                        PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                    )
                },
                modifier = Modifier.weight(1f),
                contentPadding = PaddingValues(vertical = 11.dp)
            ) {
                Icon(Icons.Default.PhotoLibrary, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(modifier = Modifier.width(6.dp))
                Text("Thử ảnh Thư viện")
            }
        }

        // 5. Real-time Prediction Results Card
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(18.dp))
                .background(BgCard)
                .border(1.2.dp, hudColor.copy(alpha = 0.45f), RoundedCornerShape(18.dp))
                .padding(16.dp)
        ) {
            val top = topResult?.topPrediction
            if (top == null) {
                Text(
                    text = "Hướng camera vào vật thể hoặc chọn 1 bức ảnh để AI phân tích...",
                    style = MaterialTheme.typography.bodyMedium,
                    color = TextSecondary
                )
            } else {
                if (topResult.isUncertain) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(10.dp))
                            .background(AccentAmber.copy(alpha = 0.16f))
                            .padding(horizontal = 10.dp, vertical = 7.dp)
                    ) {
                        Icon(
                            Icons.Default.WarningAmber,
                            contentDescription = null,
                            tint = AccentAmber,
                            modifier = Modifier.size(18.dp)
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(
                            text = topResult.uncertaintyReason ?: "Chưa chắc chắn / Vật thể lạ",
                            style = MaterialTheme.typography.labelMedium,
                            color = AccentAmber,
                            fontWeight = FontWeight.SemiBold
                        )
                    }
                    Spacer(modifier = Modifier.height(10.dp))
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "KẾT QUẢ NHẬN DIỆN",
                            style = MaterialTheme.typography.labelSmall,
                            color = TextSecondary
                        )
                        Text(
                            text = top.className,
                            style = MaterialTheme.typography.headlineSmall,
                            fontWeight = FontWeight.ExtraBold,
                            color = if (topResult.isUncertain) AccentAmber else Color(top.colorArgb)
                        )
                    }
                    Text(
                        text = "${(top.probability * 100).toInt()}%",
                        style = MaterialTheme.typography.headlineMedium,
                        fontWeight = FontWeight.ExtraBold,
                        color = if (topResult.isUncertain) AccentAmber else AccentEmerald
                    )
                }

                Spacer(modifier = Modifier.height(14.dp))

                // Probability distribution bars
                topResult.predictions.take(5).forEach { pred ->
                    val barColor = Color(pred.colorArgb)
                    Column(modifier = Modifier.padding(vertical = 4.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Text(
                                text = pred.className,
                                style = MaterialTheme.typography.bodySmall,
                                fontWeight = FontWeight.Medium
                            )
                            val extra = if (uiState.liveMode == LiveInferenceMode.CUSTOM_TRAINED) {
                                " • Tương đồng ${(pred.cosineSimilarity * 100).toInt()}%"
                            } else {
                                ""
                            }
                            Text(
                                text = "${"%.1f".format(pred.probability * 100f)}%$extra",
                                style = MaterialTheme.typography.labelSmall,
                                color = TextSecondary
                            )
                        }
                        Spacer(modifier = Modifier.height(4.dp))
                        LinearProgressIndicator(
                            progress = { pred.probability.coerceIn(0f, 1f) },
                            color = barColor,
                            trackColor = BgCardElevated,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(7.dp)
                                .clip(RoundedCornerShape(4.dp))
                        )
                    }
                }
            }
        }

        // 6. Confidence Threshold Control (for Custom Trained Mode)
        if (uiState.liveMode == LiveInferenceMode.CUSTOM_TRAINED) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(16.dp))
                    .background(BgCard)
                    .padding(14.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text(
                        text = "Ngưỡng cảnh báo vật thể lạ",
                        style = MaterialTheme.typography.labelMedium,
                        color = TextSecondary
                    )
                    Text(
                        text = "${(uiState.confidenceThreshold * 100).toInt()}%",
                        style = MaterialTheme.typography.labelMedium,
                        color = AccentCyan,
                        fontWeight = FontWeight.Bold
                    )
                }
                Slider(
                    value = uiState.confidenceThreshold,
                    onValueChange = onSetConfidenceThreshold,
                    valueRange = 0.25f..0.90f
                )
            }
        }

        Spacer(modifier = Modifier.height(16.dp))
    }
}
