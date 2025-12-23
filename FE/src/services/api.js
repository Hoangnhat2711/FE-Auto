import axios from 'axios'

const API_BASE_URL = '/api'

const api = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    'Content-Type': 'application/json',
  },
})

export default {
  // Get all projects
  getProjects: async () => {
    const response = await api.get('/projects')
    return response.data
  },

  // Get HM folders in a project
  getHMFolders: async (projectName) => {
    const response = await api.get(`/project/${projectName}/hms`)
    return response.data
  },

  // Get categories (False_Negative, True_Negative) in an HM folder
  getCategories: async (projectName, hmName) => {
    const response = await api.get(`/project/${projectName}/hm/${hmName}/categories`)
    return response.data
  },

  // Get videos in a category
  getVideos: async (projectName, hmName, categoryName) => {
    const response = await api.get(`/project/${projectName}/hm/${hmName}/category/${categoryName}/videos`)
    return response.data
  },

  // Get DeepStream reports
  getDeepStreamReports: async (projectName) => {
    const response = await api.get(`/project/${projectName}/deepstream/reports`)
    return response.data
  },

  // Get txt file content
  getTxtContent: async (filePath) => {
    const response = await api.get('/file/txt', { params: { file_path: filePath } })
    return response.data.content
  },

  // Get video URL (returns direct URL for streaming)
  getVideoUrl: (filePath) => {
    return `/api/file/video?file_path=${encodeURIComponent(filePath)}`
  },

  // Get image URL
  getImageUrl: (filePath) => {
    return `/api/file/image?file_path=${encodeURIComponent(filePath)}`
  },

  // Refresh data
  refresh: async () => {
    const response = await api.post('/refresh')
    return response.data
  },
}
