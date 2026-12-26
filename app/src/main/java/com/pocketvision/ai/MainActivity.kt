package com.pocketvision.ai

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AddCircleOutline
import androidx.compose.material.icons.filled.ArrowDropDown
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.DeleteOutline
import androidx.compose.material.icons.filled.FileOpen
import androidx.compose.material.icons.filled.ModelTraining
import androidx.compose.material.icons.filled.MoreVert
import androidx.compose.material.icons.filled.Share
import androidx.compose.material.icons.filled.Visibility
import androidx.compose.material.icons.filled.WifiOff
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.viewmodel.compose.viewModel
import com.pocketvision.ai.ml.BackboneType
import com.pocketvision.ai.ui.StudioTab
import com.pocketvision.ai.ui.StudioViewModel
import com.pocketvision.ai.ui.screens.CollectScreen
import com.pocketvision.ai.ui.screens.LiveDetectScreen
import com.pocketvision.ai.ui.screens.TrainScreen
import com.pocketvision.ai.ui.theme.AccentCyan
import com.pocketvision.ai.ui.theme.AccentEmerald
import com.pocketvision.ai.ui.theme.AccentRose
import com.pocketvision.ai.ui.theme.BgCard
import com.pocketvision.ai.ui.theme.BgDeep
import com.pocketvision.ai.ui.theme.BgSurface
import com.pocketvision.ai.ui.theme.PocketVisionTheme
import com.pocketvision.ai.ui.theme.TextSecondary

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            PocketVisionTheme {
                PocketVisionStudioApp()
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PocketVisionStudioApp(vm: StudioViewModel = viewModel()) {
    val context = LocalContext.current
    val uiState by vm.uiState.collectAsState()
    val snackbarHostState = remember { SnackbarHostState() }

    var hasCameraPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED
        )
    }

    val cameraPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasCameraPermission = granted
    }

    val importModelLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            vm.importPortableModel(uri)
        }
    }

    var showWorkspaceDropdown by remember { mutableStateOf(false) }
    var showOverflowMenu by remember { mutableStateOf(false) }
    var showNewProjectDialog by remember { mutableStateOf(false) }

    LaunchedEffect(uiState.statusBanner) {
        val msg = uiState.statusBanner
        if (!msg.isNullOrBlank()) {
            snackbarHostState.showSnackbar(msg)
            vm.clearBanner()
        }
    }

    Scaffold(
        containerColor = BgDeep,
        snackbarHost = { SnackbarHost(snackbarHostState) },
        topBar = {
            TopAppBar(
                colors = TopAppBarDefaults.topAppBarColors(containerColor = BgSurface),
                title = {
                    Box {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier
                                .clip(RoundedCornerShape(10.dp))
                                .clickable { showWorkspaceDropdown = true }
                                .padding(vertical = 4.dp, horizontal = 6.dp)
                        ) {
                            Column(modifier = Modifier.weight(1f, fill = false)) {
                                Text(
                                    text = uiState.activeWorkspace?.name ?: "PocketVision AI",
                                    style = MaterialTheme.typography.titleMedium,
                                    fontWeight = FontWeight.Bold,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                                Text(
                                    text = uiState.activeWorkspace?.backbone?.displayName ?: "",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = AccentCyan
                                )
                            }
                            Icon(Icons.Default.ArrowDropDown, contentDescription = "Chọn dự án AI")
                        }

                        DropdownMenu(
                            expanded = showWorkspaceDropdown,
                            onDismissRequest = { showWorkspaceDropdown = false }
                        ) {
                            uiState.workspaces.forEach { ws ->
                                DropdownMenuItem(
                                    text = {
                                        Column {
                                            Text(ws.name, fontWeight = FontWeight.SemiBold)
                                            Text(
                                                "${ws.classes.size} nhãn • ${ws.classes.sumOf { it.samples.size }} ảnh",
                                                style = MaterialTheme.typography.labelSmall,
                                                color = TextSecondary
                                            )
                                        }
                                    },
                                    onClick = {
                                        vm.selectWorkspace(ws.id)
                                        showWorkspaceDropdown = false
                                    }
                                )
                            }
                            DropdownMenuItem(
                                leadingIcon = {
                                    Icon(Icons.Default.AddCircleOutline, contentDescription = null, tint = AccentCyan)
                                },
                                text = { Text("Tạo mô hình AI mới...", color = AccentCyan) },
                                onClick = {
                                    showWorkspaceDropdown = false
                                    showNewProjectDialog = true
                                }
                            )
                        }
                    }
                },
                actions = {
                    // Guaranteed Offline Badge
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier
                            .clip(RoundedCornerShape(50))
                            .background(AccentEmerald.copy(alpha = 0.15f))
                            .border(1.dp, AccentEmerald.copy(alpha = 0.4f), RoundedCornerShape(50))
                            .padding(horizontal = 8.dp, vertical = 4.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Default.WifiOff,
                            contentDescription = null,
                            tint = AccentEmerald,
                            modifier = Modifier.size(13.dp)
                        )
                        Spacer(modifier = Modifier.width(4.dp))
                        Text(
                            text = "OFFLINE",
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.Bold,
                            color = AccentEmerald
                        )
                    }

                    Box {
                        IconButton(onClick = { showOverflowMenu = true }) {
                            Icon(Icons.Default.MoreVert, contentDescription = "Tùy chọn")
                        }
                        DropdownMenu(
                            expanded = showOverflowMenu,
                            onDismissRequest = { showOverflowMenu = false }
                        ) {
                            DropdownMenuItem(
                                leadingIcon = { Icon(Icons.Default.AddCircleOutline, contentDescription = null) },
                                text = { Text("Tạo dự án AI mới") },
                                onClick = {
                                    showOverflowMenu = false
                                    showNewProjectDialog = true
                                }
                            )
                            DropdownMenuItem(
                                leadingIcon = { Icon(Icons.Default.Share, contentDescription = null) },
                                text = { Text("Xuất / Chia sẻ mô hình (.pvai)") },
                                onClick = {
                                    showOverflowMenu = false
                                    vm.exportTrainedModelShareIntent { intent ->
                                        context.startActivity(intent)
                                    }
                                }
                            )
                            DropdownMenuItem(
                                leadingIcon = { Icon(Icons.Default.FileOpen, contentDescription = null) },
                                text = { Text("Nhập mô hình (.pvai.json)") },
                                onClick = {
                                    showOverflowMenu = false
                                    importModelLauncher.launch(arrayOf("application/json", "*/*"))
                                }
                            )
                            if (uiState.workspaces.size > 1) {
                                DropdownMenuItem(
                                    leadingIcon = {
                                        Icon(Icons.Default.DeleteOutline, contentDescription = null, tint = AccentRose)
                                    },
                                    text = { Text("Xóa dự án hiện tại", color = AccentRose) },
                                    onClick = {
                                        showOverflowMenu = false
                                        vm.deleteActiveWorkspace()
                                    }
                                )
                            }
                        }
                    }
                }
            )
        },
        bottomBar = {
            NavigationBar(containerColor = BgSurface) {
                NavigationBarItem(
                    selected = uiState.selectedTab == StudioTab.COLLECT,
                    onClick = { vm.selectTab(StudioTab.COLLECT) },
                    icon = { Icon(Icons.Default.CameraAlt, contentDescription = null) },
                    label = { Text(StudioTab.COLLECT.title) }
                )
                NavigationBarItem(
                    selected = uiState.selectedTab == StudioTab.TRAIN,
                    onClick = { vm.selectTab(StudioTab.TRAIN) },
                    icon = { Icon(Icons.Default.ModelTraining, contentDescription = null) },
                    label = { Text(StudioTab.TRAIN.title) }
                )
                NavigationBarItem(
                    selected = uiState.selectedTab == StudioTab.LIVE,
                    onClick = { vm.selectTab(StudioTab.LIVE) },
                    icon = { Icon(Icons.Default.Visibility, contentDescription = null) },
                    label = { Text(StudioTab.LIVE.title) }
                )
            }
        }
    ) { innerPadding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
        ) {
            if (uiState.isLoading) {
                CircularProgressIndicator(modifier = Modifier.align(Alignment.Center))
            } else {
                when (uiState.selectedTab) {
                    StudioTab.COLLECT -> CollectScreen(
                        uiState = uiState,
                        hasCameraPermission = hasCameraPermission,
                        onRequestCameraPermission = {
                            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                        },
                        onToggleLens = vm::toggleCameraLens,
                        onSelectClass = vm::selectClass,
                        onAddClass = vm::addClass,
                        onRenameClass = vm::renameClass,
                        onDeleteClass = vm::deleteClass,
                        onCaptureSingle = vm::captureCameraSample,
                        onBurstFrame = vm::onCameraFrameInCollectMode,
                        onSetBurstMode = vm::setBurstMode,
                        onImportGallery = vm::importGallerySamples,
                        onDeleteSample = vm::deleteSample,
                        resolveSampleFile = vm::getSampleFile,
                        onGoToTrain = { vm.selectTab(StudioTab.TRAIN) }
                    )

                    StudioTab.TRAIN -> TrainScreen(
                        uiState = uiState,
                        onSelectBackbone = vm::updateBackbone,
                        onUpdateHyperparams = vm::updateHyperparams,
                        onStartTraining = vm::startTraining,
                        onCancelTraining = vm::cancelTraining,
                        onExportModel = {
                            vm.exportTrainedModelShareIntent { intent ->
                                context.startActivity(intent)
                            }
                        },
                        onGoToLive = { vm.selectTab(StudioTab.LIVE) }
                    )

                    StudioTab.LIVE -> LiveDetectScreen(
                        uiState = uiState,
                        hasCameraPermission = hasCameraPermission,
                        onRequestCameraPermission = {
                            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                        },
                        onToggleLens = vm::toggleCameraLens,
                        onSetLiveMode = vm::setLiveMode,
                        onTogglePause = vm::toggleLivePause,
                        onClearStaticPhoto = vm::clearStaticTestPhoto,
                        onPickTestPhoto = vm::testSingleGalleryPhoto,
                        onAnalyzeFrame = vm::analyzeLiveFrame,
                        onSetConfidenceThreshold = vm::setConfidenceThreshold,
                        onGoToTrain = { vm.selectTab(StudioTab.TRAIN) }
                    )
                }
            }
        }
    }

    if (showNewProjectDialog) {
        NewProjectDialog(
            onDismiss = { showNewProjectDialog = false },
            onCreate = { name, backbone ->
                vm.createNewWorkspace(name, backbone)
                showNewProjectDialog = false
            }
        )
    }
}

@Composable
private fun NewProjectDialog(
    onDismiss: () -> Unit,
    onCreate: (String, BackboneType) -> Unit
) {
    var name by remember { mutableStateOf("") }
    var backbone by remember { mutableStateOf(BackboneType.MOBILENET_V3_LARGE) }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Tạo Mô Hình AI Mới", fontWeight = FontWeight.Bold) },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                OutlinedTextField(
                    value = name,
                    onValueChange = { name = it },
                    label = { Text("Tên dự án AI") },
                    placeholder = { Text("Ví dụ: Nhận diện linh kiện") },
                    singleLine = true,
                    modifier = Modifier.fillMaxWidth()
                )
                Text(
                    text = "Chọn mô hình nền (Backbone Offline):",
                    style = MaterialTheme.typography.labelMedium,
                    color = TextSecondary
                )
                BackboneType.entries.forEach { bb ->
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(10.dp))
                            .background(BgCard)
                            .clickable { backbone = bb }
                            .padding(8.dp)
                    ) {
                        RadioButton(selected = backbone == bb, onClick = { backbone = bb })
                        Column {
                            Text(bb.displayName, fontWeight = FontWeight.SemiBold)
                            Text(bb.subtitle, style = MaterialTheme.typography.labelSmall, color = TextSecondary)
                        }
                    }
                }
            }
        },
        confirmButton = {
            Button(onClick = { onCreate(name, backbone) }) {
                Text("Tạo dự án")
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text("Hủy")
            }
        }
    )
}
