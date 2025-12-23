import './ProjectSelector.css'

function ProjectSelector({ projects, selectedProject, onProjectChange }) {
  return (
    <div className="card">
      <h2>Select Project</h2>
      <div className="form-group">
        <label htmlFor="project-select">Project:</label>
        <select
          id="project-select"
          value={selectedProject?.name || ''}
          onChange={(e) => {
            const project = projects.find(p => p.name === e.target.value)
            onProjectChange(project)
          }}
        >
          <option value="">-- Select a project --</option>
          {projects.map(project => (
            <option key={project.name} value={project.name}>
              {project.name}
            </option>
          ))}
        </select>
      </div>
      {selectedProject && (
        <div className="project-info">
          <strong>Selected:</strong> {selectedProject.name}
        </div>
      )}
    </div>
  )
}

export default ProjectSelector
