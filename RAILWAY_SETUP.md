# Railway Deployment Setup

## Dataset Upload (Required)

The `completed.parquet` dataset (286 MB) is too large for Git. You need to upload it manually to Railway Volume.

### Option A: Railway Volume (Recommended)

1. **Create Volume in Railway:**
   - Go to your Railway project
   - Click "+ New" → "Volume"
   - Name: `thesis-data`
   - Mount path: `/data`

2. **Upload dataset to Volume:**
   
   **Via Railway CLI:**
   ```bash
   # Install Railway CLI
   npm i -g @railway/cli
   
   # Login
   railway login
   
   # Link to your project
   railway link
   
   # Upload dataset
   railway volume upload thesis-data data/completed.parquet /completed.parquet
   ```
   
   **Or via temporary service:**
   - Create a temporary service with volume mounted
   - Use `scp`, `rsync`, or file upload endpoint
   - Delete temporary service after upload

3. **Update mount path in Railway:**
   - Service Settings → Variables
   - No changes needed - app reads from `/app/data/completed.parquet`
   - Volume will be mounted at `/data` and accessible as `/app/data`

### Option B: Download from URL

1. **Upload dataset to cloud storage:**
   - Google Drive (get direct download link)
   - Dropbox (get direct download link)
   - AWS S3 (make file public)
   - GitHub Release

2. **Set environment variable in Railway:**
   - `DATASET_URL=https://your-storage.com/completed.parquet`

3. **Dataset will auto-download on startup**

## Index Files

Index files (Binary + VSM) are small and already committed to Git.
- Total size: 0.83 MB
- Located in: `data/index/binary/` and `data/index/vsm/`

## Environment Variables

Optional variables you can set in Railway:

- `DATASET_URL` - URL to download dataset from (if not using Volume)
- `PORT` - Auto-set by Railway (default: 8080)

## Deployment

After dataset is uploaded:

```bash
git push origin farhanzsani-brach
```

Railway will auto-deploy.

## Verify

Check logs for:
```
✓ Dataset found: /app/data/completed.parquet (299876352 bytes)
SearchPipeline initialized: X documents
Startup health: status=ok
```
