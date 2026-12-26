package com.pocketvision.ai.ui.screens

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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AutoAwesome
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.pocketvision.ai.ml.BackboneType
import com.pocketvision.ai.ml.NetworkArchitecture
import com.pocketvision.ai.ml.OnDeviceNeuralTrainer
import com.pocketvision.ai.ml.OptimizerType
import com.pocketvision.ai.ml.TrainingHyperparams
import com.pocketvision.ai.ui.StudioUiState
import com.pocketvision.ai.ui.components.TrainingCurvesChart
import com.pocketvision.ai.ui.theme.AccentAmber
import com.pocketvision.ai.ui.theme.AccentCyan
import com.pocketvision.ai.ui.theme.AccentEmerald
import com.pocketvision.ai.ui.theme.AccentRose
import com.pocketvision.ai.ui.theme.AccentViolet
import com.pocketvision.ai.ui.theme.BgCard
import com.pocketvision.ai.ui.theme.BgCardElevated
import com.pocketvision.ai.ui.theme.TextSecondary
import java.text.NumberFormat
import java.util.Locale

@Composable
fun TrainScreen(
    uiState: StudioUiState,
    onSelectBackbone: (BackboneType) -> Unit,
    onUpdateHyperparams: ((TrainingHyperparams) -> TrainingHyperparams) -> Unit,
    onStartTraining: (Boolean) -> Unit,
    onCancelTraining: () -> Unit,
    onExportModel: () -> Unit,
    onGoToLive: () -> Unit
) {
    val workspace = uiState.activeWorkspace ?: return
    val hp = workspace.hyperparams
    val totalPhotos = workspace.classes.sumOf { it.samples.size }
    val numClasses = workspace.classes.size
    val paramCount = OnDeviceNeuralTrainer.countParameters(
        inputDim = workspace.backbone.embeddingDim,
        hiddenLayers = hp.architecture.hiddenLayers,
        numClasses = numClasses.coerceAtLeast(2)
    )
    val numFmt = NumberFormat.getIntegerInstance(Locale("vi", "VN"))

    val canWarmStart = uiState.trainedModel != null &&
        uiState.trainedModel.backbone == workspace.backbone &&
        uiState.trainedModel.classIds == workspace.classes.map { it.id } &&
        uiState.trainedModel.hyperparams.architecture == hp.architecture

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        // 1. Pretrained Foundation + On-Device Backprop Explainer Card
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(16.dp))
                .background(BgCard)
                .border(1.dp, AccentViolet.copy(alpha = 0.35f), RoundedCornerShape(16.dp))
                .padding(14.dp)
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(
                    imageVector = Icons.Default.Memory,
                    contentDescription = null,
                    tint = AccentViolet,
                    modifier = Modifier.size(20.dp)
                )
                Spacer(modifier = Modifier.width(8.dp))
                Text(
                    text = "Kiến trúc Transfer Learning 100% Trên Máy",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold,
                    color = AccentViolet
                )
            }
            Spacer(modifier = Modifier.height(6.dp))
            Text(
                text = "AI đã tích hợp sẵn não bộ thị giác nền (${workspace.backbone.displayName} học từ 1,2 triệu ảnh ImageNet) ngay trong APK. Khi bấm Huấn luyện, điện thoại của bạn chạy trực tiếp thuật toán lan truyền ngược (Backpropagation) trên ${numFmt.format(paramCount)} tham số mạng nơ-ron để học thuộc vật thể riêng của bạn trong vài giây mà không cần Internet!",
                style = MaterialTheme.typography.bodySmall,
                color = TextSecondary
            )
        }

        // 2. Dataset Summary Card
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
                Text(
                    text = "Dữ liệu huấn luyện ($totalPhotos ảnh • $numClasses nhãn)",
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.Bold
                )
                val effectiveVectors = if (hp.useAugmentation) totalPhotos * 3 else totalPhotos
                Text(
                    text = "$effectiveVectors vector đặc trưng",
                    style = MaterialTheme.typography.labelMedium,
                    color = AccentCyan
                )
            }
            Spacer(modifier = Modifier.height(10.dp))
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState()),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                workspace.classes.forEach { c ->
                    val ok = c.samples.isNotEmpty()
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier
                            .clip(RoundedCornerShape(10.dp))
                            .background(BgCardElevated)
                            .padding(horizontal = 10.dp, vertical = 6.dp)
                    ) {
                        Box(
                            modifier = Modifier
                                .size(8.dp)
                                .background(Color(c.colorArgb), CircleShape)
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(
                            text = "${c.name}: ${c.samples.size} ảnh",
                            style = MaterialTheme.typography.labelMedium,
                            color = if (ok) Color.White else AccentRose
                        )
                    }
                }
            }
        }

        // 3. Training Controls & Live Convergence Chart
        TrainingCurvesChart(history = uiState.liveEpochHistory)

        if (uiState.isTraining) {
            val ep = uiState.currentEpochMetrics
            val progress = if (ep != null && ep.totalEpochs > 0) {
                ep.epoch.toFloat() / ep.totalEpochs.toFloat()
            } else {
                0.05f
            }
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(14.dp))
                    .background(BgCard)
                    .padding(14.dp)
            ) {
                LinearProgressIndicator(
                    progress = { progress },
                    color = AccentCyan,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(8.dp)
                        .clip(RoundedCornerShape(4.dp))
                )
                Spacer(modifier = Modifier.height(8.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = if (ep != null) {
                            "Đang train Epoch ${ep.epoch}/${ep.totalEpochs} • Loss ${"%.4f".format(ep.trainLoss)}"
                        } else {
                            "Đang nạp vector đặc trưng & khởi tạo trọng số..."
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = AccentCyan
                    )
                    OutlinedButton(
                        onClick = onCancelTraining,
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp)
                    ) {
                        Icon(Icons.Default.Stop, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(modifier = Modifier.width(4.dp))
                        Text("Dừng")
                    }
                }
            }
        } else {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Button(
                    onClick = { onStartTraining(false) },
                    colors = ButtonDefaults.buttonColors(containerColor = AccentCyan),
                    modifier = Modifier.weight(1.3f),
                    contentPadding = PaddingValues(vertical = 14.dp)
                ) {
                    Icon(
                        Icons.Default.PlayArrow,
                        contentDescription = null,
                        tint = Color(0xFF041322)
                    )
                    Spacer(modifier = Modifier.width(6.dp))
                    Text(
                        text = "Huấn luyện AI mới",
                        color = Color(0xFF041322),
                        fontWeight = FontWeight.Bold
                    )
                }

                if (canWarmStart) {
                    OutlinedButton(
                        onClick = { onStartTraining(true) },
                        modifier = Modifier.weight(1f),
                        contentPadding = PaddingValues(vertical = 14.dp)
                    ) {
                        Icon(Icons.Default.AutoAwesome, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(modifier = Modifier.width(6.dp))
                        Text("Học tiếp (Fine-tune)")
                    }
                }
            }
        }

        // 4. Trained Model Result Card (if model exists)
        uiState.trainedModel?.let { model ->
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(16.dp))
                    .background(BgCard)
                    .border(1.2.dp, AccentEmerald.copy(alpha = 0.5f), RoundedCornerShape(16.dp))
                    .padding(14.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(
                            Icons.Default.CheckCircle,
                            contentDescription = null,
                            tint = AccentEmerald,
                            modifier = Modifier.size(20.dp)
                        )
                        Spacer(modifier = Modifier.width(6.dp))
                        Text(
                            text = "Mô hình AI Đã Sẵn Sàng Offline",
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.Bold,
                            color = AccentEmerald
                        )
                    }
                    Text(
                        text = "${model.trainingDurationMs} ms",
                        style = MaterialTheme.typography.labelMedium,
                        color = TextSecondary
                    )
                }

                Spacer(modifier = Modifier.height(10.dp))

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    MetricBadge("Val Accuracy", "${(model.finalValAccuracy * 100).toInt()}%", AccentEmerald)
                    MetricBadge("Train Loss", "%.4f".format(model.finalTrainLoss), AccentAmber)
                    MetricBadge("Tham số", numFmt.format(model.trainableParameters), AccentCyan)
                }

                Spacer(modifier = Modifier.height(10.dp))

                model.perClassReport.forEach { rep ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(vertical = 2.dp),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            text = "• ${rep.className} (${rep.sampleCount} ảnh)",
                            style = MaterialTheme.typography.bodySmall,
                            color = TextSecondary
                        )
                        Text(
                            text = "Đúng ${(rep.accuracy * 100).toInt()}%",
                            style = MaterialTheme.typography.bodySmall,
                            fontWeight = FontWeight.SemiBold,
                            color = Color.White
                        )
                    }
                }

                Spacer(modifier = Modifier.height(12.dp))

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Button(
                        onClick = onGoToLive,
                        colors = ButtonDefaults.buttonColors(containerColor = AccentEmerald),
                        modifier = Modifier.weight(1.3f)
                    ) {
                        Text(
                            text = "Thử Camera Live ngay",
                            color = Color(0xFF032015),
                            fontWeight = FontWeight.Bold
                        )
                    }
                    OutlinedButton(
                        onClick = onExportModel,
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.Default.Share, contentDescription = null, modifier = Modifier.size(17.dp))
                        Spacer(modifier = Modifier.width(6.dp))
                        Text("Xuất file AI")
                    }
                }
            }
        }

        // 5. Hyperparameters Configuration Card
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(16.dp))
                .background(BgCard)
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Text(
                text = "Cấu hình Mạng Nơ-ron & Siêu tham số",
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.Bold
            )

            // Backbone selection
            Text(
                text = "Mô hình nền trích xuất đặc trưng (Pretrained Backbone)",
                style = MaterialTheme.typography.labelMedium,
                color = TextSecondary
            )
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                BackboneType.entries.forEach { bb ->
                    val selected = workspace.backbone == bb
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(12.dp))
                            .background(if (selected) AccentCyan.copy(alpha = 0.14f) else BgCardElevated)
                            .border(
                                width = 1.dp,
                                color = if (selected) AccentCyan else Color.Transparent,
                                shape = RoundedCornerShape(12.dp)
                            )
                            .clickable(enabled = !uiState.isTraining) { onSelectBackbone(bb) }
                            .padding(10.dp)
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(bb.displayName, fontWeight = FontWeight.Bold, style = MaterialTheme.typography.bodyMedium)
                            Text(bb.subtitle, style = MaterialTheme.typography.bodySmall, color = TextSecondary)
                        }
                    }
                }
            }

            // Network Architecture
            Text(
                text = "Kiến trúc tầng phân loại (${numFmt.format(paramCount)} tham số huấn luyện)",
                style = MaterialTheme.typography.labelMedium,
                color = TextSecondary
            )
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                NetworkArchitecture.entries.forEach { arch ->
                    val selected = hp.architecture == arch
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(12.dp))
                            .background(if (selected) AccentViolet.copy(alpha = 0.16f) else BgCardElevated)
                            .border(
                                width = 1.dp,
                                color = if (selected) AccentViolet else Color.Transparent,
                                shape = RoundedCornerShape(12.dp)
                            )
                            .clickable(enabled = !uiState.isTraining) {
                                onUpdateHyperparams { it.copy(architecture = arch) }
                            }
                            .padding(10.dp)
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(arch.displayName, fontWeight = FontWeight.Bold, style = MaterialTheme.typography.bodyMedium)
                            Text(arch.description, style = MaterialTheme.typography.bodySmall, color = TextSecondary)
                        }
                    }
                }
            }

            // Optimizer
            Text(
                text = "Thuật toán tối ưu (Optimizer)",
                style = MaterialTheme.typography.labelMedium,
                color = TextSecondary
            )
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OptimizerType.entries.forEach { opt ->
                    FilterChip(
                        selected = hp.optimizer == opt,
                        onClick = { onUpdateHyperparams { it.copy(optimizer = opt) } },
                        enabled = !uiState.isTraining,
                        label = { Text(opt.displayName) }
                    )
                }
            }

            // Epochs Slider
            Column {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text("Số vòng lặp (Epochs)", style = MaterialTheme.typography.labelMedium, color = TextSecondary)
                    Text("${hp.epochs} epochs", style = MaterialTheme.typography.labelMedium, color = AccentCyan, fontWeight = FontWeight.Bold)
                }
                Slider(
                    value = hp.epochs.toFloat(),
                    onValueChange = { v ->
                        onUpdateHyperparams { it.copy(epochs = (v.toInt() / 5 * 5).coerceAtLeast(15)) }
                    },
                    valueRange = 15f..160f,
                    enabled = !uiState.isTraining
                )
            }

            // Learning Rate Chips
            Column {
                Text(
                    text = "Tốc độ học (Learning Rate — Cosine Annealing)",
                    style = MaterialTheme.typography.labelMedium,
                    color = TextSecondary
                )
                Spacer(modifier = Modifier.height(4.dp))
                val lrChoices = listOf(0.0005f, 0.001f, 0.002f, 0.005f)
                Row(
                    modifier = Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    lrChoices.forEach { lr ->
                        FilterChip(
                            selected = kotlin.math.abs(hp.learningRate - lr) < 1e-5f,
                            onClick = { onUpdateHyperparams { it.copy(learningRate = lr) } },
                            enabled = !uiState.isTraining,
                            label = { Text(lr.toString()) }
                        )
                    }
                }
            }

            // 3x Data Augmentation Toggle
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "Tăng cường dữ liệu 3x (Data Augmentation)",
                        style = MaterialTheme.typography.bodyMedium,
                        fontWeight = FontWeight.SemiBold
                    )
                    Text(
                        text = "Tự động lật gương + zoom cắt trung tâm & tăng tương phản giúp học tốt dù ít ảnh",
                        style = MaterialTheme.typography.bodySmall,
                        color = TextSecondary
                    )
                }
                Spacer(modifier = Modifier.width(8.dp))
                Switch(
                    checked = hp.useAugmentation,
                    onCheckedChange = { checked ->
                        onUpdateHyperparams { it.copy(useAugmentation = checked) }
                    },
                    enabled = !uiState.isTraining
                )
            }
        }

        Spacer(modifier = Modifier.height(16.dp))
    }
}

@Composable
private fun MetricBadge(label: String, value: String, color: Color) {
    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        modifier = Modifier
            .clip(RoundedCornerShape(12.dp))
            .background(BgCardElevated)
            .padding(horizontal = 14.dp, vertical = 8.dp)
    ) {
        Text(value, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold, color = color)
        Text(label, style = MaterialTheme.typography.labelSmall, color = TextSecondary)
    }
}
