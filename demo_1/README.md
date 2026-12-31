# 電商使用者行為分析與購買預測

**E-commerce User Behavior Analysis & Purchase Prediction**

## 一、專題簡介

本專題使用 Python
分析電商使用者的瀏覽與購物行為，並練習建立機器學習模型，探索使用者是否會完成購買，以及購買金額的預測方式。

專題以 `baseline_ml_data.csv`
作為練習資料，透過資料清理、特徵處理、模型訓練與評估，熟悉資料分析及機器學習的基本流程。

-   **專題類型：** Python 資料分析／機器學習實作
-   **資料集：** `baseline_ml_data.csv`
-   **主要工具：**
    Python、Pandas、NumPy、Scikit-learn、Matplotlib
-   **資料來源：** 巨匠電腦上課檔案
-   **實作環境：** Jupyter Notebook

## 二、研究目的

1.  整理電商使用者的瀏覽及購物資料，練習資料清理與前處理。
2.  將使用者行為及背景欄位轉換為模型可使用的特徵。
3.  建立購買行為分類模型，預測使用者是否購買。
4.  練習以回歸模型預測購買金額。
5.  透過模型評估指標了解預測結果與模型表現。

## 三、使用工具與技術

  工具／技術         實作內容
  ------------------ ----------------------------------------
  Python             資料處理與模型實作
  Pandas             資料讀取、整理、缺失值與重複資料處理
  NumPy              數值運算與資料操作
  Scikit-learn       資料切分、特徵標準化、模型建立及評估
  One-Hot Encoding   將類別型欄位轉換為模型可使用的數值特徵
  StandardScaler     標準化數值型特徵
  Jupyter Notebook   程式碼撰寫與實驗紀錄

## 四、資料集欄位

資料集包含使用者資訊、瀏覽行為及購買結果等欄位。

  欄位                說明
  ------------------- ----------------------
  `session_id`        使用者工作階段識別碼
  `age`               年齡
  `monthly_income`    每月收入
  `device`            使用裝置
  `traffic_source`    流量來源
  `campaign`          行銷活動
  `segment`           使用者分群
  `session_hour`      工作階段發生時段
  `is_weekend`        是否為週末
  `page_view`         瀏覽頁面數
  `add_to_cart`       加入購物車行為
  `purchase_amount`   購買金額
  `purchased`         是否購買（0／1）


## 五、資料前處理

1.  **資料檢查：** 檢視資料內容、欄位型態、缺失值及重複資料。
2.  **重複資料處理：** 移除重複資料列。
3.  **缺失值處理：**
    -   數值欄位 `age`、`monthly_income`：以中位數填補缺失值。
    -   類別欄位
        `device`、`traffic_source`、`campaign`、`segment`：以「未知」填補缺失值。
4.  **移除識別欄位：** 將 `session_id` 自模型特徵中移除。
5.  **類別特徵轉換：** 對
    `device`、`traffic_source`、`campaign`、`segment` 使用 One-Hot
    Encoding。
6.  **數值特徵標準化：** 使用 `StandardScaler` 處理數值特徵，例如
    `age`、`monthly_income`、`session_hour`、`is_weekend`、`page_view`、`add_to_cart`。
7.  **資料集切分：** 將資料區分為訓練集與測試集；分類任務使用
    `purchased`
    作為目標欄位，並可透過分層抽樣維持訓練集與測試集的類別比例。

## 六、模型建立

### 1. 購買行為分類（Classification）

-   **預測目標：** `purchased`
-   **目標值：** 0（未購買）、1（已購買）
-   **模型：** Logistic Regression
-   **目的：** 根據使用者特徵及瀏覽行為，預測是否完成購買。
-   **評估方式：**
    Accuracy、Precision、Recall、F1-score

### 2. 購買金額預測（Regression）

-   **預測目標：** `purchase_amount`
-   **模型：** Linear Regression
-   **目的：** 練習以回歸方法預測購買金額。
-   **評估方式：** MSE（Mean Squared Error）【待補：實際評估結果】

> 分類與回歸是不同的預測任務，使用的目標欄位及評估指標也不同。請依實際
> Notebook 中完成的程式碼與結果，確認各模型的最終設定。

## 七、分析結果

### 分類模型結果

-   Accuracy： 0.8583（85.83%）
-   Precision： 0.4000（40.00%）
-   Recall： 0.0482（4.82%）
-   F1-score： 0.0860（8.60%）

Accuracy 為 85.83%，但 Recall 僅為 4.82%，顯示模型雖然具有一定的整體預測準確率，卻較難辨識實際會購買的客戶。

### 分類模型：混淆矩陣

**混淆矩陣：**

| 實際值＼預測值 | 預測未購買（0） | 預測購買（1） |
|---|---:|---:|
| 實際未購買（0） | 511 | 6 |
| 實際購買（1） | 79 | 4 |

從混淆矩陣也可以發現，83 筆實際購買資料中，只有 4 筆被正確預測，代表模型仍有改善空間。

**結果說明：**

- **True Negative（TN）：511** — 實際未購買，模型也正確預測為未購買。
- **False Positive（FP）：6** — 實際未購買，但模型錯誤預測為購買。
- **False Negative（FN）：79** — 實際購買，但模型錯誤預測為未購買。
- **True Positive（TP）：4** — 實際購買，模型也正確預測為購買。

### 回歸模型結果

-   MSE： 59,499.92
-   訓練資料： 330 筆
-   測試資料： 83 筆

使用 413 筆已購買資料建立購買金額預測模型，MSE 為 59,499.92，仍有進一步改善預測準確度的空間。

## 八、專題學習收穫

透過本次實作，練習以下資料分析與機器學習流程：

-   使用 Pandas 檢查及整理資料。
-   處理數值與類別欄位的缺失值。
-   使用 One-Hot Encoding 進行類別特徵轉換。
-   使用 StandardScaler 進行數值特徵標準化。
-   區分分類與回歸問題，理解不同目標欄位及評估指標的用途。
-   使用 Scikit-learn 建立及評估機器學習模型。

## 九、專案資訊

-   **完成日期：** 2026/10/07
