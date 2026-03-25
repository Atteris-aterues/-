import { ref, reactive, onMounted } from 'vue'

export const API_BASE = 'http://1.15.244.161:8080'

export const currentView = ref('workspace')
export const apiStatus = reactive({ ready: true, text: 'API 服务就绪' })
export const toast = reactive({ show: false, msg: '', type: 'error' })

export const models = ref([])
export const currentModel = ref(null)
export const categories = ref([])
export const selectedCategories = ref([])
export const overlay = ref('false')

export const uploadState = reactive({
  isDragging: false,
  isProcessing: false,
  showResult: false,
  progress: 0,
  statusText: '[INFO] 正在与 API 建立连接...',
  originalImgSrc: '',
  segmentedImgSrc: '',
  fileName: ''
})

export const historyData = ref([])
export const fileInput = ref(null)
export const displaySize = reactive({ w: 0, h: 0 })
export const selectedFile = ref(null)  // 移到这里，与其他 ref 声明在一起

export function switchView(viewId) {
  currentView.value = viewId
}

function setStatusError() {
  apiStatus.ready = false
  apiStatus.text = 'API 异常'
}

export async function fetchModels() {
  try {
    const res = await fetch(`${API_BASE}/api/models`)
    if (!res.ok) throw new Error(`服务器错误 (${res.status})`)
    const data = await res.json()
    models.value = Array.isArray(data) ? data : []
    const init = models.value.find(m => m.enabled) || models.value[0] || null
    currentModel.value = init
    if (currentModel.value && currentModel.value.id) {
      await fetchCategories(currentModel.value.id)
    }
  } catch (e) {
    const now = new Date().toISOString()
    models.value = [
      { id: 'deeplabv3-resnet50', name: 'DeepLab-ResNet50', description: '精度与速度均衡，通用性强', inputSize: [512, 512], numClasses: 21, colormap: [], enabled: true, createdAt: now },
      { id: 'unet-medical', name: 'MobileNet + UNet', description: '轻量快速，适合快速推理', inputSize: [512, 512], numClasses: 2, colormap: [], enabled: false, createdAt: now },
      { id: 'fcn-resnet50', name: 'PSPNet-ResNet50', description: '高精度，增强训练数据，适合高质量分割', inputSize: [512, 512], numClasses: 21, colormap: [], enabled: false, createdAt: now }
    ]
    currentModel.value = models.value[0]
    showError('获取模型列表失败，已使用内置模型')
    await fetchCategories(currentModel.value.id)
  }
}

export function selectModel(model) {
  currentModel.value = model
  selectedCategories.value = []
  if (currentModel.value && currentModel.value.id) {
    fetchCategories(currentModel.value.id)
  }
}

export async function fetchModelById(id) {
  try {
    const res = await fetch(`${API_BASE}/api/models/${encodeURIComponent(id)}`)
    if (!res.ok) throw new Error(`服务器错误 (${res.status})`)
    const data = await res.json()
    if (data && data.id) currentModel.value = data
  } catch (e) {
    showError('获取模型详情失败')
  }
}

export async function fetchCategories(modelId) {
  try {
    const url = modelId ? `${API_BASE}/api/categories?modelId=${encodeURIComponent(modelId)}` : `${API_BASE}/api/categories`
    const res = await fetch(url)
    if (!res.ok) throw new Error(`服务器错误 (${res.status})`)
    const data = await res.json()
    categories.value = Array.isArray(data) ? data : []
  } catch (e) {
    categories.value = [
      { name: 'background', index: 0, color: [0, 0, 0] },
      { name: 'person', index: 1, color: [220, 20, 60] },
      { name: 'car', index: 2, color: [0, 0, 142] }
    ]
  }
  // 默认全不选
  selectedCategories.value = []
}

export function triggerFileInput() {
  if (fileInput.value) fileInput.value.click()
}

export function handleFileChange(event) {
  console.log('handleFileChange called', event.target.files)  // 添加调试日志
  if (event.target.files && event.target.files.length) {
    selectedFile.value = event.target.files[0]
    console.log('selectedFile set to:', selectedFile.value)  // 添加调试日志
    // 可以添加一个提示，告诉用户文件已选择
    showError(`已选择文件: ${selectedFile.value.name}`, 'success')
  }
}

export function handleDrop(event) {
  uploadState.isDragging = false
  if (event.dataTransfer.files && event.dataTransfer.files.length) {
    selectedFile.value = event.dataTransfer.files[0]
    console.log('dropped file:', selectedFile.value)  // 添加调试日志
    showError(`已选择文件: ${selectedFile.value.name}`, 'success')
  }
}

let toastTimeout
export function showError(msg, type = 'error') {
  toast.msg = msg
  toast.type = type
  toast.show = true
  clearTimeout(toastTimeout)
  toastTimeout = setTimeout(() => { toast.show = false }, 4000)
}

export function resetSystem() {
  uploadState.isProcessing = false
  uploadState.showResult = false
  uploadState.originalImgSrc = ''
  uploadState.segmentedImgSrc = ''
  selectedFile.value = null
  if (fileInput.value) fileInput.value.value = ''
}

export function downloadResult() {
  if (!uploadState.segmentedImgSrc) return
  const link = document.createElement('a')
  link.href = uploadState.segmentedImgSrc
  link.download = 'semantic_mask.png'
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)
}

export function setDisplaySize(w, h) {
  displaySize.w = w
  displaySize.h = h
}

export async function submitForSegmentation() {
  console.log('submitForSegmentation called, selectedFile:', selectedFile.value)  // 添加调试日志
  
  if (!selectedFile.value) {
    showError('请先选择图片文件')
    return
  }
  
  
  
  await handleFile(selectedFile.value)
}

export async function handleFile(file) {
  if (!file.type.startsWith('image/')) return showError('不支持的文件类型，请上传 JPG 或 PNG 格式。')
  if (file.size > 10 * 1024 * 1024) return showError('图片体积过大！请上传不超过 10MB 的图片。')

  const localUrl = URL.createObjectURL(file)
  uploadState.originalImgSrc = localUrl
  uploadState.fileName = file.name
  uploadState.isProcessing = true
  uploadState.showResult = false
  uploadState.progress = 0

  let progress = 0
  const progressInterval = setInterval(() => {
    progress += Math.random() * 5
    if (progress > 85) progress = 85
    uploadState.progress = progress
    if (progress > 20) uploadState.statusText = '[INFO] API 请求发送中...'
    if (progress > 50) uploadState.statusText = '[INFO] 等待后端响应...'
  }, 300)

  try {
    const formData = new FormData()
    formData.append('file', file)
    if (currentModel.value && currentModel.value.id) {
      formData.append('modelId', currentModel.value.id)
    }
    formData.append('overlay', overlay.value)
    
    // 如果没有手动选择类别，默认发送所有类别
    const categoriesToSubmit = selectedCategories.value.length > 0 
      ? selectedCategories.value 
      : categories.value.map(c => c.index);

    if (categoriesToSubmit.length > 0) {
      categoriesToSubmit.forEach(idx => {
        formData.append('categories', String(idx))
      })
    }

    const response = await fetch(`${API_BASE}/api/predict`, {
      method: 'POST',
      body: formData
    })
    if (!response.ok) throw new Error(`服务器错误 (${response.status})`)

    const blob = await response.blob()
    if (blob.type.includes('text/html') || blob.type.includes('application/json')) {
      throw new Error('接口未返回图片，请检查服务设置')
    }

    const resultUrl = URL.createObjectURL(blob)
    clearInterval(progressInterval)
    uploadState.progress = 100
    uploadState.statusText = '[SUCCESS] 结果返回，即将渲染...'

    setTimeout(() => {
      uploadState.isProcessing = false
      uploadState.showResult = true
      uploadState.segmentedImgSrc = resultUrl
      historyData.value.unshift({
        id: Date.now(),
        name: file.name,
        mask: resultUrl,
        time: new Date().toLocaleDateString() + ' ' + new Date().toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit', second: '2-digit' })
      })
    }, 500)
  } catch (error) {
    clearInterval(progressInterval)
    resetSystem()
    showError(`请求失败: ${error.message}`)
    setStatusError()
  }
}

export function injectAnimations() {
  const style = document.createElement('style')
  style.innerHTML = '@keyframes scan { 0% { top: 0; } 50% { top: 100%; } 100% { top: 0; } } @keyframes spin { 100% { transform: rotate(360deg); } }'
  document.head.appendChild(style)
}