# 日語肥欣訓練（PWA）

每日香港時間 **06:00**（UTC `22:00`）自動更新嘅 5 位日語訓練員手機練習 App：

1. **自動/他動詞訓練員**（5 題互動選項卡，夾近 5 日清單）
2. **日本瑣碎事訓練員**（3 篇 N5～N4 帶振假名短文）
3. **日常穿戴日語訓練員**（5 題互動選項卡，夾近 5 日清單）
4. **N4訓練員（受身/使役）**（朝早 5 題中級＋改完可選 5 條混合式）
5. **N4訓練員（謙讓/尊敬）**（5 題，限定 10 組敬語動詞）

> **私隱**：所有作答紀錄、分數同進度只存喺你自己部手機瀏覽器（`localStorage`），**唔會**上傳返 GitHub。

## 一次設定（你只需做呢 2 步）

### 1. 加入你嘅 AI API key（鎖喺保險箱，無人睇到）
> 因為 Google AI Studio（Gemini）喺香港有地區限制，改用 **OpenRouter**（免費註冊、香港直接用得到）：
1. 去 https://openrouter.ai/keys 免費註冊／登入 → 撳 **Create Key**，複製嗰串 `sk-or-...`
2. 直接打開 https://github.com/leunger0603/nihongo-daily/settings/secrets/actions
3. 撳 **New repository secret**
4. Name 填：`OPENROUTER_API_KEY`
5. Secret 貼入你嗰串 `sk-or-...` → 撳 **Add secret**

*(如將來有非香港帳號嘅 Gemini API key，亦可直接填 `GEMINI_API_KEY`。)*

### 2. 手動試跑一次＋加到手機主畫面
- **試跑**：去 repo 頂部 **Actions** → 左邊揀 **Daily Japanese Trainer Update** → 撳 **Run workflow**，跑完後大約 1 分鐘網站就會更新成今日最新題目。
- **加到主畫面**：
  - iPhone（Safari）：開網址 → 分享掣 → **加入主畫面**
  - Android（Chrome）：開網址 → 右上角 `⋮` → **加到主畫面**

## 檔案說明
- `PROMPT.md`：唯一份 SOP 規則檔（日後改規則只改呢份就得）
- `index.html` / `manifest.json` / `sw.js`：手機 PWA 網頁外殼（每次開優先讀取最新 `data/daily.json`）
- `data/daily.json`：今日 5 份訓練內容
- `history/auto.json`、`history/wear.json`：近 5 日防撞題備忘清單
- `scripts/generate_daily.py`：每日聯絡 Gemini API 出題嘅腳本
- `.github/workflows/daily.yml`：每日香港時間 `06:00` 自動排程（內置 `2026-12-31` 暫停一日）
