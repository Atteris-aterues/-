<script setup>
import { 
  currentView, 
  apiStatus, 
  uploadState, 
  historyData, 
  switchView, 
  triggerFileInput, 
  handleFileChange, 
  handleDrop, 
  resetSystem, 
  downloadResult, 
  toast,
  fileInput,
  models,
  currentModel,
  selectModel,
  categories,
  selectedCategories,
  overlay,
  selectedFile,
  submitForSegmentation
} from './App.js';
import { fetchModels, injectAnimations } from './App.js';
import { onMounted } from 'vue';

onMounted(() => {
  injectAnimations();
  fetchModels();
});
</script>

<template>
  <div class="app-container">
    <!-- 侧边栏 -->
    <aside class="sidebar">
      <div class="brand">
        <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="url(#gradient)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <defs>
            <linearGradient id="gradient" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stop-color="#6366f1" />
              <stop offset="100%" stop-color="#a855f7" />
            </linearGradient>
          </defs>
          <path d="M2 12h4l3-9 5 18 3-9h5" />
        </svg>
        IntelliSeg AI
      </div>
      <nav>
        <div 
          class="nav-item" 
          :class="{ active: currentView === 'workspace' }" 
          @click="switchView('workspace')"
        >
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg> 工作台 (Workspace)
        </div>
        <div 
          class="nav-item" 
          :class="{ active: currentView === 'models' }" 
          @click="switchView('models')"
        >
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg> 模型库 (Models)
        </div>
        <div 
          class="nav-item" 
          :class="{ active: currentView === 'history' }" 
          @click="switchView('history')"
        >
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><polyline points="10 9 9 9 8 9"/></svg> 历史记录 (History)
        </div>
      </nav>
    </aside>

    <!-- 主内容区 -->
    <main class="main-content">
      <header>
        <div style="font-weight: 600; color: var(--text-muted);">语义分割图像处理系统</div>
        <div style="display: flex; align-items: center; gap: 12px;">
          <span :style="{ background: apiStatus.ready ? 'var(--success)' : 'var(--danger)' }" style="width: 8px; height: 8px; border-radius: 50%; display: inline-block;"></span>
          <span style="font-size: 0.875rem; font-weight: 500;">{{ apiStatus.text }}</span>
        </div>
      </header>

      <!-- 工作台视图 -->
      <div v-if="currentView === 'workspace'" class="view-section active">
        <div class="settings-grid">
          <div class="setting-item"><div class="setting-label">当前模型</div><div class="setting-value">{{ currentModel ? currentModel.name : '未选择' }}</div></div>
          <div class="setting-item"><div class="setting-label">类别数</div><div class="setting-value">{{ currentModel ? currentModel.numClasses : '-' }}</div></div>
          <div class="setting-item"><div class="setting-label">输入尺寸</div><div class="setting-value">{{ currentModel && currentModel.inputSize ? (currentModel.inputSize.join(' × ')) : '-' }}</div></div>
          <div class="setting-item"><div class="setting-label">推理加速状态</div><div class="setting-value" style="color: var(--success);">torch.no_grad() Active</div></div>
        </div>

        <div class="glass-card">
          <div class="card-header"><span>类别选择与叠加设置</span></div>
          <div style="display:flex; gap:16px; align-items: center; flex-wrap: wrap; margin-bottom: 12px;">
            <span style="font-size:0.875rem; color: var(--text-muted);">叠加显示 (overlay):</span>
            <button class="btn-action" @click="overlay = overlay === 'true' ? 'false' : 'true'">
              {{ overlay === 'true' ? '掩膜与原图叠加 (true)' : '仅显示掩膜 (false)' }}
            </button>
          </div>
          <div style="margin-bottom:12px; font-size:0.875rem; color: var(--text-muted);">选择需要分割的类别（可多选）</div>
          <div style="display:flex; gap:8px; flex-wrap: wrap;">
            <button 
              v-for="c in categories" 
              :key="c.index" 
              class="btn-action" 
              :style="selectedCategories.includes(c.index) ? 'background:#eef2ff; border-color:#818cf8; color:#3730a3;' : ''"
              @click="selectedCategories = selectedCategories.includes(c.index) ? selectedCategories.filter(i => i !== c.index) : [...selectedCategories, c.index]"
            >
              <span style="width:10px; height:10px; border-radius:50%; display:inline-block; margin-right:8px; vertical-align:middle;" :style="{ background: 'rgb(' + c.color.join(',') + ')' }"></span>
              {{ c.name }} ({{ c.index }})
            </button>
          </div>

          <!-- 上传界面 -->
          <!-- 上传界面 - 修改这部分 -->
<div v-if="!uploadState.isProcessing && !uploadState.showResult">
  <div class="card-header"><span>输入数据源 (Input Tensor Source)</span></div>
  
  <!-- 文件选择区域 -->
  <div 
    class="upload-zone" 
    :class="{ dragover: uploadState.isDragging, 'has-file': selectedFile }"
    @click="triggerFileInput"
    @dragover.prevent="uploadState.isDragging = true"
    @dragleave.prevent="uploadState.isDragging = false"
    @drop.prevent="handleDrop"
  >
    <div class="upload-icon">
      <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
        <polyline points="17 8 12 3 7 8"/>
        <line x1="12" y1="3" x2="12" y2="15"/>
      </svg>
    </div>
    <h3 style="margin-bottom: 8px;">
      {{ selectedFile ? selectedFile.name : '拖拽图像文件至此，或点击浏览' }}
    </h3>
    <p v-if="!selectedFile" style="color: var(--text-muted); font-size: 0.875rem;">
      支持类型：JPG / PNG 等常见格式 | 文件大小限制：10MB
    </p>
    <p v-else style="color: var(--success); font-size: 0.875rem;">
      ✓ 已选择文件 ({{ (selectedFile.size / 1024).toFixed(2) }} KB)
    </p>
    <input 
      type="file" 
      ref="fileInput" 
      @change="handleFileChange" 
      accept="image/png, image/jpeg, image/jpg" 
      style="display: none;"
    >
    <button class="btn-upload" type="button" @click.stop="triggerFileInput">
      {{ selectedFile ? '重新选择' : '选择本地文件' }}
    </button>
  </div>
  
  <!-- 提交按钮区域 -->
  <div style="margin-top: 24px; display: flex; justify-content: center;">
    <button 
      class="btn-submit" 
      @click="submitForSegmentation"
      :disabled="!selectedFile"
      :class="{ 'btn-disabled': !selectedFile }"
    >
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
        <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>
        <polyline points="22 4 12 14.01 9 11.01"/>
      </svg>
      开始语义分割
    </button>
  </div>
</div>

          <!-- 处理中界面 -->
          <div v-if="uploadState.isProcessing" class="processing-view" style="display: block;">
            <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="url(#gradient)" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" style="animation: spin 3s linear infinite;">
              <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/><circle cx="12" cy="12" r="4"/>
            </svg>
            <h3 style="margin-top: 1.5rem; margin-bottom: 0.5rem;">AI 推理进行中...</h3>
            <div class="progress-container">
              <div class="progress-bar" :style="{ width: uploadState.progress + '%' }">
                <div class="progress-glow"></div>
              </div>
            </div>
            <div class="status-text">{{ uploadState.statusText }}</div>
          </div>

          <!-- 结果展示界面 -->
          <div v-if="uploadState.showResult" class="result-view" style="display: block;">
            <div class="card-header">
              <span>推理结果 (Inference Output)</span>
              <button class="btn-action btn-primary-outline" @click="resetSystem">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/></svg>重新分析
              </button>
            </div>
            <div class="flex-container">
              <div class="image-panel">
                <div class="panel-header"><span class="badge original">输入原图 (Input)</span></div>
                <div class="image-wrapper">
                  <img :src="uploadState.originalImgSrc" alt="原图">
                  <div class="scan-line" style="opacity: 1; animation: scan 2s ease-in-out;"></div>
                </div>
              </div>
              <div class="image-panel">
                <div class="panel-header">
                  <span class="badge segmented">语义分割结果 (Mask)</span>
                  <button class="btn-action" @click="downloadResult">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>保存
                  </button>
                </div>
                <div class="image-wrapper">
                  <img :src="uploadState.segmentedImgSrc" alt="分割结果" style="filter: none;">
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- 模型库视图 -->
      <div v-if="currentView === 'models'" class="view-section active">
        <div class="card-header">
          <span>本地模型库管理</span>
          <button class="btn-action" @click="fetchModels()">刷新模型列表</button>
        </div>
        <div class="grid-cards">
          <div 
            v-for="m in models" 
            :key="m.id" 
            class="data-card" 
            @click="selectModel(m)"
            :style="currentModel && currentModel.id === m.id ? 'outline: 2px solid var(--primary);' : ''"
          >
            <div class="info">
              <div style="display:flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
                <h4>{{ m.name }}</h4>
                <span class="status-badge" :class="currentModel && currentModel.id === m.id ? 'status-active' : 'status-idle'">
                  {{ currentModel && currentModel.id === m.id ? '当前运行中' : '已就绪' }}
                </span>
              </div>
              <p>{{ m.description }}</p>
              <p style="margin-top: 12px; font-size: 0.75rem; color: #94a3b8;">
                输入尺寸: {{ m.inputSize ? m.inputSize.join(' × ') : '-' }} | 类别数: {{ m.numClasses }}
              </p>
            </div>
          </div>
        </div>
      </div>

      <!-- 历史记录视图 -->
      <div v-if="currentView === 'history'" class="view-section active">
        <h2 style="margin-bottom: 1.5rem; color: var(--text-main);">本地推理历史记录</h2>
        <div class="grid-cards">
          <div v-if="historyData.length === 0" style="color: var(--text-muted); padding: 2rem 0;">暂无分割记录。请在工作台处理图片后查看。</div>
          <div v-for="item in historyData" :key="item.id" class="data-card">
            <img :src="item.mask" alt="历史掩码">
            <div class="info">
              <h4>{{ item.name }}</h4>
              <p>完成时间：{{ item.time }}</p>
              <span class="status-badge status-active" style="margin-top:12px;">分割成功</span>
            </div>
          </div>
        </div>
      </div>
    </main>

    <!-- Toast 提示 -->
    <div id="toast" :class="{ show: toast.show, success: toast.type === 'success' }">
      <svg v-if="toast.type === 'error'" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#ef4444" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
      <svg v-else width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#10b981" stroke-width="2"><polyline points="20 6 9 17 4 12"/></svg>
      <span>{{ toast.msg }}</span>
    </div>
  </div>
</template>

<style src="./App.css"></style>
