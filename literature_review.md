# 文獻探討

標題殺人指數：財經新聞標題用語與實際股價反應之檢索與落差分析（第二十組）

本研究橫跨三個領域：財經文字與股價的關係、媒體標題的誇張現象、以及資訊檢索方法。以下依序整理，並說明本研究的位置。

## 一、財經文字與股價

**從人工詞典開始。** Tetlock (2007) 以《華爾街日報》每日專欄的文字衡量媒體悲觀程度，發現悲觀程度高時股價隨後下跌、之後回升，極端的悲觀或樂觀也伴隨較大的成交量。這篇研究確立了「媒體用詞與股價有關」的出發點。Tetlock、Saar-Tsechansky 與 Macskassy (2008) 把分析單位從整體市場推進到個別公司的新聞，以新聞中負面詞的比例預測公司盈餘與股票報酬，發現負面詞比例越高，後續盈餘越低，股價對這類資訊有短暫的反應不足。

**通用詞典不適用於財經。** 上述研究使用一般用途的情緒詞典。Loughran 與 McDonald (2011) 針對美國公司年報（10-K）建立財務專用詞表，指出一般詞典裡許多被歸為負面的詞，在財務語境中並不帶負面意義。這篇研究說明詞典必須貼合領域，是後來財經文字分析的標準參考。

**用市場反應取代人工判斷。** Jegadeesh 與 Wu (2013) 更進一步，不再由人把詞分成正面、負面，而是以市場對年報的反應來決定每個詞的權重。他們發現以此衡量的年報語氣與市場反應顯著相關，並主張「詞的權重怎麼給」至少和「詞表列得全不全」一樣重要。

**本研究的主要參考：Ke、Kelly 與 Xiu (2019)。** 這篇研究以道瓊通訊社（Dow Jones Newswires）1989 至 2017 年的新聞為資料，提出 SESTM 方法，分三步驟：(1) 對每個詞計算「含該詞的新聞中，股價上漲的比例」，保留明顯偏離一半且出現次數足夠的詞作為情緒詞；(2) 以只有正、負兩個主題的主題模型估計每個詞的權重，其中每篇新聞的情緒由其對應報酬的排名決定；(3) 以帶懲罰項的最大概似法為新文章計分。資料處理上，他們只保留標註到單一公司的新聞。本研究採用其中兩項做法：只保留提及單一個股的標題，以及用上漲比例篩選用語。

**與本研究的差異。** 上述研究的目的都是用文字預測或解釋報酬。本研究把方向反過來：以股價作為客觀基準，檢驗標題用語的強度是否與事實相符。此外，上述研究多以英文長文本（專欄、年報、新聞全文）為對象，本研究處理的是中文的新聞標題，文字極短。

## 二、媒體標題的誇張

Ahern 與 Sosyura (2015) 以併購傳聞的報導為資料，研究財經媒體追求聳動標題的誘因如何影響報導的正確性。他們發現較正確的報導來自較資深、具專業背景的記者，較不正確的報導則用語含糊、偏好知名公司；投資人未能充分分辨，使標的公司股價先過度反應、之後反轉。這篇研究提供了「財經媒體有誇大誘因」的實證依據。

Chakraborty、Paranjape、Kakarla 與 Ganguly (2016) 處理一般新聞網站的釣魚式標題（clickbait），以分類器自動偵測，準確率 93%。這類研究把標題誇張視為可量化的文字特徵，但判斷依據是文體，而非標題內容是否與事實相符。

**與本研究的差異。** 財經標題有一個其他標題沒有的特性：標題描述的漲跌有可查證的數字。本研究因此不需要人工判斷標題是否誇張，而是直接以實際漲跌幅衡量。

## 三、資訊檢索方法

**向量空間模型與評估。** Manning、Raghavan 與 Schütze (2008) 的教科書（本課程用書）整理了 TF-IDF 向量空間模型與檢索評估指標，是本研究的基準模型與評估架構的依據。

**機率式檢索。** Robertson 與 Zaragoza (2009) 回顧機率相關性架構，說明其模型假設以及由此推導出的排序函數，包含 BM25 與 BM25F，並討論參數調整。本研究的 BM25 即依此實作，並在 2024 年資料內調整 k1 與 b。

**語言模型與平滑。** Zhai 與 Lafferty (2001) 比較查詢概似語言模型的平滑方法（Jelinek-Mercer、Dirichlet prior、absolute discounting），發現檢索表現對平滑方式敏感：短查詢以 Dirichlet 較佳，長查詢以 Jelinek-Mercer 較佳。本研究的查詢是遮蔽後的新聞標題，屬短查詢；實驗結果也是 Dirichlet 平滑最佳，與其發現一致。

**中文關鍵詞擷取。** Chien、Huang 與 Chien (1997) 提出以 PAT tree 擷取中文關鍵詞的方法，不依賴詞典，適合新詞與領域用語。本研究以此概念擷取標題中的候選詞組：統計字串頻率與前後鄰接字的分布，以關聯強度與前後文獨立性判斷詞組是否完整。本研究以 n-gram 統計實作相同的判準，並未實作 PAT tree 資料結構本身。

**財經領域的向量模型。** Tang 與 Yang (2025) 建立財經領域的文字向量評測 FinMTEB，涵蓋中英文 64 個資料集、7 種任務，發現通用評測的成績與財經任務的表現只有弱相關，而且在財經語意相似度任務上，簡單的詞袋方法勝過複雜的稠密向量模型。這與本研究的結果一致：在財經短文本上，稀疏檢索（BM25、語言模型）與句向量的差距很小。

## 四、本研究的位置

| 面向 | 既有研究 | 本研究 |
|---|---|---|
| 文字與股價的方向 | 用文字預測或解釋報酬 | 用股價檢驗文字 |
| 文本 | 英文專欄、年報、新聞全文 | 中文新聞標題 |
| 誇張的判準 | 文體特徵，或人工判斷 | 實際漲跌幅 |
| 檢索的相關性答案 | 人工標註 | 由股價自動產生 |

本研究的貢獻有三：(1) 提出以股價作為相關性判準的「相似標題檢索」任務，讓數千則查詢都有免標註的評估答案，並比較八種檢索模型；(2) 建立中文財經標題的「詞彙—漲跌幅對照表」，並以隔年資料驗證；(3) 定義標題殺人指數，衡量標題用語暗示的漲跌與實際漲跌的落差。

## 參考文獻

Ahern, K. R., & Sosyura, D. (2015). Rumor has it: Sensationalism in financial media. *The Review of Financial Studies*, 28(7), 2050–2093.

Chakraborty, A., Paranjape, B., Kakarla, S., & Ganguly, N. (2016). Stop clickbait: Detecting and preventing clickbaits in online news media. *2016 IEEE/ACM International Conference on Advances in Social Networks Analysis and Mining (ASONAM)*. arXiv:1610.09786.

Chien, L.-F., Huang, T.-I., & Chien, M.-C. (1997). PAT-tree-based keyword extraction for Chinese information retrieval. *Proceedings of the 20th Annual International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR ’97)*, 50–58.

Jegadeesh, N., & Wu, D. (2013). Word power: A new approach for content analysis. *Journal of Financial Economics*, 110(3), 712–729.

Ke, Z. T., Kelly, B. T., & Xiu, D. (2019). *Predicting returns with text data* (NBER Working Paper No. 26186). National Bureau of Economic Research.

Loughran, T., & McDonald, B. (2011). When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks. *The Journal of Finance*, 66(1), 35–65.

Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to information retrieval*. Cambridge University Press.

Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval*, 3(4), 333–389.

Tang, Y., & Yang, Y. (2025). *FinMTEB: Finance massive text embedding benchmark*. arXiv:2502.10990.

Tetlock, P. C. (2007). Giving content to investor sentiment: The role of media in the stock market. *The Journal of Finance*, 62(3), 1139–1168.

Tetlock, P. C., Saar-Tsechansky, M., & Macskassy, S. (2008). More than words: Quantifying language to measure firms’ fundamentals. *The Journal of Finance*, 63(3), 1437–1467.

Zhai, C., & Lafferty, J. (2001). A study of smoothing methods for language models applied to ad hoc information retrieval. *Proceedings of the 24th Annual International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR ’01)*.
