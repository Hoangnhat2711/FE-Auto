import { useState, useEffect } from 'react'
import api from '../services/api'
import './RuleView.css'

function RuleView({ projectName, onBack }) {
  const [hmFolders, setHmFolders] = useState([])
  const [categories, setCategories] = useState([])
  const [videos, setVideos] = useState([])

  const [selectedHM, setSelectedHM] = useState('')
  const [selectedCategory, setSelectedCategory] = useState('')

  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  // Load HM folders on mount
  useEffect(() => {
    loadHMFolders()
  }, [projectName])

  // Load categories when HM is selected
  useEffect(() => {
    if (selectedHM) {
      loadCategories(selectedHM)
    } else {
      setCategories([])
      setSelectedCategory('')
      setVideos([])
    }
  }, [selectedHM, projectName])

  // Load videos when category is selected
  useEffect(() => {
    if (selectedHM && selectedCategory) {
      loadVideos(selectedHM, selectedCategory)
    } else {
      setVideos([])
    }
  }, [selectedHM, selectedCategory, projectName])

  const loadHMFolders = async () => {
    try {
      setLoading(true)
      setError(null)
      const data = await api.getHMFolders(projectName)
      setHmFolders(data)
      // Auto-select first HM if available
      if (data.length > 0) {
        setSelectedHM(data[0].name)
      }
    } catch (err) {
      setError('Failed to load HM folders: ' + err.message)
    } finally {
      setLoading(false)
    }
  }

  const loadCategories = async (hmName) => {
    try {
      setError(null)
      const data = await api.getCategories(projectName, hmName)
      setCategories(data)
      // Auto-select first category if available
      if (data.length > 0) {
        setSelectedCategory(data[0].name)
      }
    } catch (err) {
      setError('Failed to load categories: ' + err.message)
    }
  }

  const loadVideos = async (hmName, categoryName) => {
    try {
      setLoading(true)
      setError(null)
      const data = await api.getVideos(projectName, hmName, categoryName)
      setVideos(data)
    } catch (err) {
      setError('Failed to load videos: ' + err.message)
    } finally {
      setLoading(false)
    }
  }

  const handleHMChange = (e) => {
    setSelectedHM(e.target.value)
  }

  const handleCategoryChange = (e) => {
    setSelectedCategory(e.target.value)
  }

  return (
    <div className="rule-view">
      <button className="back-btn" onClick={onBack}>
        ← Back to Section Selection
      </button>

      <h2>Rule Results - {projectName}</h2>

      {error && <div className="error">{error}</div>}

      {/* Filters */}
      <div className="filters">
        <div className="form-group">
          <label htmlFor="hm-select">Select HM:</label>
          <select
            id="hm-select"
            value={selectedHM}
            onChange={handleHMChange}
            disabled={hmFolders.length === 0}
          >
            <option value="">-- Select HM --</option>
            {hmFolders.map(hm => (
              <option key={hm.name} value={hm.name}>
                {hm.name}
              </option>
            ))}
          </select>
        </div>

        <div className="form-group">
          <label htmlFor="category-select">Select Category:</label>
          <select
            id="category-select"
            value={selectedCategory}
            onChange={handleCategoryChange}
            disabled={categories.length === 0}
          >
            <option value="">-- Select Category --</option>
            {categories.map(cat => (
              <option key={cat.name} value={cat.name}>
                {formatCategoryName(cat.name)}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Results Count */}
      {!loading && videos.length > 0 && (
        <div className="results-count">
          Found {videos.length} video{videos.length !== 1 ? 's' : ''}
        </div>
      )}

      {/* Loading */}
      {loading && <div className="loading">Loading videos...</div>}

      {/* Videos Grid */}
      {!loading && videos.length === 0 && selectedHM && selectedCategory && (
        <div className="empty-state">No videos found in this category</div>
      )}

      {!loading && videos.length > 0 && (
        <div className="videos-grid">
          {videos.map((video, index) => (
            <div key={index} className="video-card">
              <div className="video-card-header">
                <div className="video-card-name">{video.name}</div>
                <div className="video-card-prefix">{video.prefix}</div>
              </div>
              <video
                controls
                preload="metadata"
                src={api.getVideoUrl(video.path)}
              >
                Your browser does not support video playback.
              </video>
              <div className="video-card-footer">
                {formatFileSize(video.path)}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function formatCategoryName(name) {
  // Convert False_Negative to False Negative
  return name.replace(/_/g, ' ')
}

function formatFileSize(filePath) {
  // This is a placeholder - actual file size would need to be returned from API
  return 'Video file'
}

export default RuleView
