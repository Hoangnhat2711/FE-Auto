import { useState, useEffect } from 'react'
import api from '../services/api'
import './DeepStreamView.css'

function DeepStreamView({ projectName, onBack }) {
  const [reports, setReports] = useState([])
  const [selectedReport, setSelectedReport] = useState(null)
  const [txtContent, setTxtContent] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => {
    loadReports()
  }, [projectName])

  const loadReports = async () => {
    try {
      setLoading(true)
      setError(null)
      const data = await api.getDeepStreamReports(projectName)
      setReports(data)
    } catch (err) {
      setError('Failed to load reports: ' + err.message)
    } finally {
      setLoading(false)
    }
  }

  const handleReportClick = async (report) => {
    try {
      setSelectedReport(report)
      const content = await api.getTxtContent(report.txt_path)
      setTxtContent(content)
    } catch (err) {
      console.error('Failed to load txt content:', err)
    }
  }

  return (
    <div className="deepstream-view">
      <button className="back-btn" onClick={onBack}>
        ← Back to Section Selection
      </button>

      <h2>DeepStream Reports - {projectName}</h2>

      {error && <div className="error">{error}</div>}

      {loading ? (
        <div className="loading">Loading reports...</div>
      ) : reports.length === 0 ? (
        <div className="empty-state">No DeepStream reports found</div>
      ) : (
        <div className="deepstream-content">
          {/* Reports List */}
          <div className="reports-list">
            <h3>Select a Report</h3>
            <div className="reports-items">
              {reports.map(report => (
                <div
                  key={report.timestamp}
                  className={`report-item ${selectedReport?.timestamp === report.timestamp ? 'active' : ''}`}
                  onClick={() => handleReportClick(report)}
                >
                  <div className="report-item-timestamp">
                    {formatTimestamp(report.timestamp)}
                  </div>
                  <div className="report-item-files">
                    <span className="file-badge txt">TXT</span>
                    {report.image_file && (
                      <span className="file-badge img">IMG</span>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Report Detail */}
          {selectedReport && (
            <div className="report-detail">
              <h3>Report Details</h3>
              <div className="report-detail-content">
                {selectedReport.image_path && (
                  <div className="report-image-section">
                    <h4>Chart</h4>
                    <img
                      src={api.getImageUrl(selectedReport.image_path)}
                      alt="Report chart"
                      className="report-image"
                    />
                  </div>
                )}
                <div className="report-txt-section">
                  <h4>Classes Average</h4>
                  <pre className="report-txt-content">{txtContent}</pre>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

function formatTimestamp(timestamp) {
  // Format: 20251215_165333 -> 2025-12-15 16:53:33
  const match = timestamp.match(/(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})/)
  if (match) {
    const [, year, month, day, hour, min, sec] = match
    return `${year}-${month}-${day} ${hour}:${min}:${sec}`
  }
  return timestamp
}

export default DeepStreamView
