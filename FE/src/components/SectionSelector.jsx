import './SectionSelector.css'

function SectionSelector({ onSectionChange }) {
  return (
    <div className="section-selector">
      <h2 style={{ textAlign: 'center', marginBottom: '20px' }}>Select Section to View</h2>
      <div className="section-buttons">
        <button
          className="section-btn"
          onClick={() => onSectionChange('deepstream')}
        >
          DeepStream Reports
        </button>
        <button
          className="section-btn"
          onClick={() => onSectionChange('rule')}
        >
          Rule Results
        </button>
      </div>
    </div>
  )
}

export default SectionSelector
