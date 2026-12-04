# PhonoGuard — Phase 1 Starter Kit

## Ye kya hai

Phase 0 (planning / feature freeze) aur Phase 1 (setup) ka starter code.
Isse seedha kaam shuru kar sakte ho — khaali dhancha taiyaar hai,
us par Phase 2 (audio pipeline), Phase 3 (physics layers) aur Phase 4 (ML layers)
banenge.

## Project structure

```
phase-1-starter-kit/
├── README.md                  # setup steps (ye file)
├── backend/
│   ├── requirements.txt       # Python packages
│   ├── schema.sql             # PostgreSQL tables (seedha DB mein chala sakte ho)
│   └── app/
│       ├── __init__.py
│       ├── main.py            # FastAPI app + endpoints
│       ├── database.py        # DB connection
│       ├── models.py          # 6 tables (users, audio_files, analyses,
│       │                      # layer_results, evidence, fir_reports)
│       ├── schemas.py         # request/response formats
│       └── audio.py           # audio ko 16kHz mono wav mein badalna + SHA-256
└── uploads/                   # uploaded audio files yahan save hongi (khud ban jayegi)
```

## Setup — step by step

### 1. Zaroori cheezein install karo

- Python 3.10 ya usse upar
- PostgreSQL 14 ya usse upar
- ffmpeg (mp3/m4a files ke liye) — `sudo apt install ffmpeg` (Linux) ya
  https://ffmpeg.org se (Windows/Mac)

### 2. Database banao

```sql
CREATE DATABASE phonoguard;
```

### 3. Tables banao (2 tareeke — koi ek)

**Tareeka A — schema.sql se:**
```bash
psql -U postgres -d phonoguard -f backend/schema.sql
```

**Tareeka B — app khud bana lega:**
Server pehli baar chalte hi tables bana leta hai (`main.py` mein likha hai).

### 4. Backend setup

```bash
cd backend
python -m venv venv
# Windows (PowerShell):
venv\Scripts\Activate.ps1
# Mac/Linux:
source venv/bin/activate
pip install -r requirements.txt
```

### 5. Database ka address batayo

```bash
# Windows (PowerShell) — Khan ka laptop Windows hai, isliye ye wala:
$env:DATABASE_URL="postgresql://postgres:TUMHARA_PASSWORD@localhost:5432/phonoguard"
# Mac/Linux:
export DATABASE_URL="postgresql://postgres:TUMHARA_PASSWORD@localhost:5432/phonoguard"
```
Note: `$env:` sirf usi PowerShell window mein rehta hai — jis window mein server chalana hai, usi mein ye command chalao.

### 6. Server chalao

```bash
uvicorn app.main:app --reload
```

Server chalega: http://127.0.0.1:8000

### 7. Test karo

Browser mein kholo: http://127.0.0.1:8000/health
Dikhna chahiye: `{"status": "ok", "service": "phonoguard-api"}`

Audio upload test — sabse easy tareeka Swagger se (browser mein, koi command nahi):
1. Browser mein kholo: http://127.0.0.1:8000/docs
2. `POST /api/v1/audio/upload` par click karo → **Try it out** → file choose karo → **Execute**
3. Jawaab mein `audio_id`, `duration_seconds` aur `file_hash` aana chahiye.

Command se karna ho to PowerShell mein `curl` mat likhna — Windows PowerShell mein `curl`
asli curl nahi hai, `Invoke-WebRequest` ka alias hai, isliye `-F "file=@..."` wala command
fail hoga. `curl.exe` likho:
```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/v1/audio/upload" -F "file=@test-audio.wav"
```

API ki poori list (Swagger docs): http://127.0.0.1:8000/docs

## Abhi kya kaam karta hai (Phase 1)

- `GET /health` — server zinda hai ya nahi
- `POST /api/v1/audio/upload` — audio file upload, SHA-256 hash, 16kHz mono
  mein convert, duration nikaalna, database mein save
- `POST /api/v1/analysis/{audio_id}` — analysis row banta hai
  (11 layers abhi **nahi** chalte — woh Phase 3/4 mein aayenge)
- `GET /api/v1/analysis/{analysis_id}` — analysis aur uske layer results dekhna

## Abhi kya nahi hai (aage aayega)

- Login / JWT auth — `user_id` abhi khaali rehta hai, auth Phase 1 ke baad judega
- 11 layers — Phase 3 (physics) aur Phase 4 (ML)
- Risk score / Green-Yellow-Red — Phase 5
- FIR-style report aur evidence upload — Phase 6
- Admin dashboard — Phase 7
- Mobile app screens — React Native app alag se banega, is backend se API se judega

## Agle steps (solo — kaam baantna nahi hai)

1. GitHub repo banao (`phonoguard`), ye starter kit daalo.
2. Priority order solo ke liye: pehle detection engine (physics + ML layers), phir mobile app (result dikhana), phir FIR-style report, aur aakhir mein dashboard ka basic version.
3. Phase 1 ka "done" matlab: `/health` chalta hai, audio upload hota hai,
   database mein row banti hai — teeno check karke aage badho.
4. Phase 2: `audio.py` mein noise kam karna aur spectrogram banana.
