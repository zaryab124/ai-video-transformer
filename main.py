import os
import uuid
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import anthropic
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = FastAPI(title="School Transformation AI")

# CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"], # React/Vite default ports
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

class NarrationRequest(BaseModel):
    school_name: str
    district: str
    language: str
    theme: str
    num_before_images: int
    num_after_images: int
    num_activity_images: int

@app.post("/api/upload")
async def upload_project(
    school_name: str = Form(...),
    district: str = Form(...),
    before_images: List[UploadFile] = File(...),
    after_images: List[UploadFile] = File(...),
    activity_images: List[UploadFile] = File(...),
    logo: Optional[UploadFile] = File(None)
):
    project_id = f"{school_name.replace(' ', '_')}_{uuid.uuid4().hex[:8]}"
    project_dir = os.path.join(UPLOAD_DIR, project_id)
    os.makedirs(project_dir, exist_ok=True)
    
    def save_files(files: List[UploadFile], prefix: str):
        saved_count = 0
        for i, file in enumerate(files):
            if file.filename:
                file_path = os.path.join(project_dir, f"{prefix}_{i}_{file.filename}")
                with open(file_path, "wb") as buffer:
                    buffer.write(file.file.read())
                saved_count += 1
        return saved_count

    b_count = save_files(before_images, "before")
    a_count = save_files(after_images, "after")
    act_count = save_files(activity_images, "activity")
    
    if logo and logo.filename:
        save_files([logo], "logo")
        
    return {
        "success": True,
        "project_id": project_id,
        "message": f"Uploaded {b_count} before, {a_count} after, {act_count} activity images"
    }

@app.post("/api/generate-narration")
async def generate_narration(req: NarrationRequest):
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key or api_key.startswith("sk-ant-api03-..."):
        raise HTTPException(status_code=500, detail="Anthropic API key not configured")
        
    client = anthropic.Anthropic(api_key=api_key)
    
    prompt = f"""
    You are an expert documentary scriptwriter. Create a short, cinematic narration script (60-90 seconds) 
    for a school transformation project.
    
    Project Details:
    - School Name: {req.school_name}
    - District: {req.district}
    - Language: {req.language}
    - Theme: {req.theme}
    
    Visuals to accompany:
    - {req.num_before_images} images showing previous poor conditions
    - {req.num_after_images} images showing the transformed, beautiful school
    - {req.num_activity_images} images showing students actively learning and playing
    
    The script should follow this structure:
    1. Opening hook (5 seconds)
    2. The struggle/Before (15 seconds)
    3. The transformation/After (20 seconds)
    4. The impact/Activity (15 seconds)
    5. Ending inspirational call to action (5 seconds)
    
    Format the response clearly with sections.
    Also provide a Facebook caption and YouTube description at the end.
    """
    
    try:
        response = client.messages.create(
            model="claude-3-sonnet-20240229",
            max_tokens=1500,
            temperature=0.7,
            messages=[
                {"role": "user", "content": prompt}
            ]
        )
        
        content = response.content[0].text
        
        return {
            "success": True,
            "narration_script": content,
            "social_captions": "Extracted from the text above" # Can be parsed more precisely if needed
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/projects")
async def list_projects():
    if not os.path.exists(UPLOAD_DIR):
        return {"projects": []}
        
    projects = []
    for item in os.listdir(UPLOAD_DIR):
        if os.path.isdir(os.path.join(UPLOAD_DIR, item)):
            projects.append(item)
            
    return {"projects": projects}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
