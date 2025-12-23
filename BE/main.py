from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager
from pydantic import BaseModel
import os
from pathlib import Path
from typing import List, Optional
import aiofiles

# Hardcoded path to experiments folder
EXPERIMENTS_PATH = "/Users/tranhoangnhat/Downloads/Automation_test_tool_v1/experiments"

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    app.state.experiments_path = EXPERIMENTS_PATH
    yield
    # Shutdown
    pass

app = FastAPI(
    title="Experiments Viewer API",
    description="API for viewing experiments data",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Pydantic models
class ProjectInfo(BaseModel):
    name: str
    path: str


class HMFolder(BaseModel):
    name: str
    path: str


class CategoryFolder(BaseModel):
    name: str
    path: str


class VideoInfo(BaseModel):
    name: str
    path: str
    prefix: str  # Parent folder path as prefix


class DeepStreamReport(BaseModel):
    timestamp: str
    txt_file: str
    image_file: Optional[str]
    txt_path: str
    image_path: Optional[str]


def get_experiments_path() -> Path:
    return Path(app.state.experiments_path)


@app.get("/")
async def root():
    return {"message": "Experiments Viewer API", "experiments_path": EXPERIMENTS_PATH}


@app.get("/api/projects", response_model=List[ProjectInfo])
async def get_projects():
    """Get list of all project folders in experiments directory"""
    exp_path = get_experiments_path()
    if not exp_path.exists():
        raise HTTPException(status_code=404, detail="Experiments path not found")

    projects = []
    for item in exp_path.iterdir():
        if item.is_dir() and not item.name.startswith('.'):
            projects.append(ProjectInfo(name=item.name, path=str(item)))

    return projects


@app.get("/api/project/{project_name}/hms", response_model=List[HMFolder])
async def get_hm_folders(project_name: str):
    """Get list of HM folders (HM05, HM06, etc.) in a project"""
    exp_path = get_experiments_path()
    project_path = exp_path / project_name

    if not project_path.exists():
        raise HTTPException(status_code=404, detail="Project not found")

    hm_folders = []
    for item in project_path.iterdir():
        if item.is_dir() and item.name.startswith('HM') or item.name.startswith('hm'):
            hm_folders.append(HMFolder(name=item.name, path=str(item)))

    return hm_folders


@app.get("/api/project/{project_name}/hm/{hm_name}/categories", response_model=List[CategoryFolder])
async def get_categories(project_name: str, hm_name: str):
    """Get list of categories (False_Negative, True_Negative) in an HM folder"""
    exp_path = get_experiments_path()
    hm_path = exp_path / project_name / hm_name

    if not hm_path.exists():
        raise HTTPException(status_code=404, detail="HM folder not found")

    categories = []
    for item in hm_path.iterdir():
        if item.is_dir() and ('Negative' in item.name or 'negative' in item.name):
            categories.append(CategoryFolder(name=item.name, path=str(item)))

    return categories


@app.get("/api/project/{project_name}/hm/{hm_name}/category/{category_name}/videos", response_model=List[VideoInfo])
async def get_videos(project_name: str, hm_name: str, category_name: str):
    """Get all video files in a category folder with their parent folder as prefix"""
    exp_path = get_experiments_path()
    category_path = exp_path / project_name / hm_name / category_name

    if not category_path.exists():
        raise HTTPException(status_code=404, detail="Category folder not found")

    videos = []
    for device_folder in category_path.iterdir():
        if device_folder.is_dir():
            for session_folder in device_folder.iterdir():
                if session_folder.is_dir():
                    for file in session_folder.iterdir():
                        if file.is_file() and file.suffix.lower() == '.mp4':
                            # Create prefix from parent folder names
                            prefix = f"{device_folder.name}/{session_folder.name}"
                            videos.append(VideoInfo(
                                name=file.name,
                                path=str(file),
                                prefix=prefix
                            ))

    return videos


@app.get("/api/project/{project_name}/deepstream/reports", response_model=List[DeepStreamReport])
async def get_deepstream_reports(project_name: str):
    """Get all DeepStream reports (txt and image pairs)"""
    exp_path = get_experiments_path()
    deepstream_path = exp_path / project_name / "deepstream_reports"

    if not deepstream_path.exists():
        raise HTTPException(status_code=404, detail="DeepStream reports folder not found")

    reports = []
    charts_path = deepstream_path / "charts"

    # Find all txt files
    for item in deepstream_path.iterdir():
        if item.is_file() and item.suffix.lower() == '.txt' and 'classes_average' in item.name:
            # Extract timestamp from filename
            # Format: classes_average_20251215_165333.txt
            parts = item.stem.split('_')
            if len(parts) >= 3:
                timestamp = '_'.join(parts[-2:])

                # Look for corresponding image
                image_path = None
                image_file = None
                if charts_path.exists():
                    for img in charts_path.iterdir():
                        if img.is_file() and timestamp in img.name:
                            image_path = str(img)
                            image_file = img.name
                            break

                reports.append(DeepStreamReport(
                    timestamp=timestamp,
                    txt_file=item.name,
                    image_file=image_file,
                    txt_path=str(item),
                    image_path=image_path
                ))

    # Sort by timestamp descending
    reports.sort(key=lambda x: x.timestamp, reverse=True)
    return reports


@app.get("/api/file/txt")
async def get_txt_file(file_path: str):
    """Get content of a txt file"""
    file = Path(file_path)
    if not file.exists():
        raise HTTPException(status_code=404, detail="File not found")

    async with aiofiles.open(file, mode='r') as f:
        content = await f.read()

    return {"content": content}


@app.get("/api/file/video")
async def get_video_file(file_path: str):
    """Stream a video file"""
    file = Path(file_path)
    if not file.exists():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(
        path=str(file),
        media_type='video/mp4',
        filename=file.name
    )


@app.get("/api/file/image")
async def get_image_file(file_path: str):
    """Serve an image file"""
    file = Path(file_path)
    if not file.exists():
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(
        path=str(file),
        media_type='image/png'
    )


@app.post("/api/refresh")
async def refresh_data():
    """Refresh/Reload data from experiments folder"""
    # This endpoint can be used to trigger a refresh of cached data
    # For now, it just returns success
    return {"message": "Data refreshed successfully"}
