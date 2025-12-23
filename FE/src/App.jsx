import { useState, useEffect } from 'react'
import api from './services/api'
import ProjectSelector from './components/ProjectSelector'
import SectionSelector from './components/SectionSelector'
import DeepStreamView from './components/DeepStreamView'
import RuleView from './components/RuleView'
import './App.css'

function App() {
  const [projects, setProjects] = useState([])
  const [selectedProject, setSelectedProject] = useState(null)
  const [selectedSection, setSelectedSection] = useState(null) // 'deepstream' or 'rule'
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [refreshing, setRefreshing] = useState(false)

  // Load projects on mount
  useEffect(() => {
    loadProjects()
  }, [])

  const loadProjects = async () => {
    try {
      setLoading(true)
      setError(null)
      const data = await api.getProjects()
      setProjects(data)
      // Auto-select first project if available
      if (data.length > 0 && !selectedProject) {
        setSelectedProject(data[0])
      }
    } catch (err) {
      setError('Failed to load projects: ' + err.message)
    } finally {
      setLoading(false)
    }
  }

  const handleRefresh = async () => {
    setRefreshing(true)
    try {
      await api.refresh()
      await loadProjects()
    } catch (err) {
      setError('Failed to refresh: ' + err.message)
    } finally {
      setRefreshing(false)
    }
  }

  const handleProjectChange = (project) => {
    setSelectedProject(project)
    setSelectedSection(null)
  }

  const handleSectionChange = (section) => {
    setSelectedSection(section)
  }

  return (
    <div className="app">
      <div className="container">
        {/* Header */}
        <header className="header">
          <h1>Experiments Viewer</h1>
          <button
            className="refresh-btn"
            onClick={handleRefresh}
            disabled={refreshing}
          >
            {refreshing ? 'Refreshing...' : 'Refresh Data'}
          </button>
        </header>

        {/* Error */}
        {error && <div className="error">{error}</div>}

        {/* Loading */}
        {loading && <div className="loading">Loading projects...</div>}

        {/* Project Selector */}
        {!loading && projects.length > 0 && (
          <ProjectSelector
            projects={projects}
            selectedProject={selectedProject}
            onProjectChange={handleProjectChange}
          />
        )}

        {/* Empty State */}
        {!loading && projects.length === 0 && (
          <div className="empty-state">
            No projects found in experiments folder
          </div>
        )}

        {/* Section Selector */}
        {selectedProject && !selectedSection && (
          <SectionSelector onSectionChange={handleSectionChange} />
        )}

        {/* DeepStream View */}
        {selectedProject && selectedSection === 'deepstream' && (
          <DeepStreamView
            projectName={selectedProject.name}
            onBack={() => setSelectedSection(null)}
          />
        )}

        {/* Rule View */}
        {selectedProject && selectedSection === 'rule' && (
          <RuleView
            projectName={selectedProject.name}
            onBack={() => setSelectedSection(null)}
          />
        )}
      </div>
    </div>
  )
}

export default App
