---
title: ISLES 病灶檢視與量化
emoji: 🧠
colorFrom: gray
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
license: apache-2.0
---

# ISLES 病灶檢視與量化

ISLES 格式之 **DWI / ADC / 病灶 mask（NIfTI）** 上傳後，可檢視軸向切片疊圖、連續播放、並下載結構化 **report.json**。

> **聲明**：本專案僅供研究、教學與演算法展示；**非醫療器材**，不取代醫師臨床判讀。請遵守資料使用條款與個資規範。

## 線上給醫師／同仁連結（推薦：Hugging Face Spaces）

Gradio 網頁需有 Python 執行環境，**無法**只靠 GitHub Pages 託管互動介面。常見做法是 **GitHub 放程式碼 + Hugging Face Spaces 跑 Gradio**，得到固定網址（例如 `https://huggingface.co/spaces/你的帳號/專案名`）。

### 步驟摘要

1. **GitHub 建立新 repository**（建議只放本資料夾內「要上傳的檔案」，勿提交 `data_sources/` 等大型資料）。
2. 在本機專案目錄執行（請先確認 `.gitignore` 已排除大檔）：

   ```bash
   git init
   git add app.py gradio_mvp.py requirements.txt README.md .gitignore
   git add prepare_isles_case.py download_isles.py download_data.py build_tracts_json.py
   git add public_demo/
   git commit -m "Initial commit: ISLES lesion viewer"
   git branch -M main
   git remote add origin https://github.com/你的帳號/你的repo.git
   git push -u origin main
   ```

3. 登入 [Hugging Face](https://huggingface.co/) → **New Space** → **Create**。
4. Space 設定建議：
   - **SDK**：Gradio  
   - **Hardware**：可先選免費 CPU（若 NIfTI 很大再考慮升級）。
5. **連結 GitHub**：在 Space 的 **Settings → Repository** 連到你的 repo，或直接用 HF 網頁上傳檔案（與本目錄相同結構：`app.py` 在根目錄）。
6. 建置完成後，Space 頁面網址即為**可分享給醫師的連結**。

### 內建示範資料（`public_demo/`）

本 repo 含 **`public_demo/ISLES-2022`**：一筆 **sub-strokecase0001** 的 `dwi`／`adc`／`msk`（NIfTI）及 BIDS **`.json` sidecar** 與 `dataset_description.json`。  
Gradio 會**優先**讀此目錄，因此 **Hugging Face Spaces 開啟後會自動載入 demo**，無需先上傳檔案。

若改用自己的資料，仍可透過上傳欄位覆蓋；本機開發若已解壓完整 ISLES 至 `data_sources/...`，程式會改讀該路徑（見 `gradio_mvp.py`）。

> 使用 ISLES 資料請遵守原資料集授權條款（見 `public_demo/ISLES-2022/dataset_description.json` 或官方說明）。

### Spaces 的 `README.md`

若使用「從 GitHub 同步」的 Space，根目錄的 `README.md` 可保留本檔案開頭的 **YAML frontmatter**（`sdk: gradio`、`app_file: app.py`），方便 Hugging Face 辨識。

---

## 本機執行

```bash
python -m pip install -r requirements.txt
python gradio_mvp.py
```

瀏覽器開啟：`http://127.0.0.1:7860`

雲端與 CI 可用：

```bash
python app.py
```

---

## 專案檔案說明

| 檔案 | 說明 |
|------|------|
| `app.py` | Spaces / 雲端進入點（`0.0.0.0` + `PORT`） |
| `gradio_mvp.py` | 介面與分析邏輯 |
| `requirements.txt` | Python 依賴 |
| `download_isles.py` | 下載 ISLES 資料（本機用，勿提交下載後資料夾） |

---

## 資料與授權

- 公開資料集請遵守原資料集授權（例如 ISLES、Medical Segmentation Decathlon 等）。
- **切勿**將可識別病人之資料上傳至公開 GitHub 或公開 Space。

---

## 疑難排解

- **連續播放按鈕無法使用**：請 `pip install -U "gradio>=4.44"`。
- **建置失敗**：確認 `requirements.txt` 可於 Linux（Spaces 預設環境）安裝；若需系統套件再於 Space 新增對應設定。
