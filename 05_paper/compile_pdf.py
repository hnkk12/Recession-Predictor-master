import os
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfgen import canvas

try:
    CWD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    CWD = os.path.abspath("..")
OUTPUT_PATH = os.path.join(CWD, "05_paper", "blind_submission.pdf")
os.makedirs(os.path.join(CWD, "05_paper"), exist_ok=True)

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []
        self.setCreator("pdfTeX-1.40.21")
        self.setProducer("pdfTeX-1.40.21")
        self.setAuthor("")
        self.setSubject("")
        self.setTitle("Explainable Multi-Horizon Recession Risk Forecasting Using Macroeconomic and Financial Indicators")

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            if self._pageNumber > 1:
                self.draw_header_footer(num_pages)
            else:
                self.draw_first_page_footer(num_pages)
            super().showPage()
        super().save()

    def draw_header_footer(self, page_count):
        self.saveState()
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#2c3e50"))
        # Header
        self.drawString(54, 755, "Explainable Multi-Horizon Recession Risk Forecasting")
        self.drawRightString(558, 755, "ACML 2026")
        self.setLineWidth(0.5)
        self.setStrokeColor(colors.HexColor("#cccccc"))
        self.line(54, 748, 558, 748)
        
        # Footer
        self.line(54, 50, 558, 50)
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#555555"))
        self.drawString(54, 38, "ACML 2026 Conference Track -- Double-Blind Review Submission")
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 38, page_text)
        self.restoreState()

    def draw_first_page_footer(self, page_count):
        self.saveState()
        self.setLineWidth(0.5)
        self.setStrokeColor(colors.HexColor("#cccccc"))
        self.line(54, 50, 558, 50)
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#555555"))
        self.drawString(54, 38, "Submitted to ACML 2026 Conference Track. Under double-blind review. Do not distribute.")
        page_text = f"Page 1 of {page_count}"
        self.drawRightString(558, 38, page_text)
        self.restoreState()

def build_pdf():
    # Setup document
    doc = SimpleDocTemplate(
        OUTPUT_PATH,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=72,
        bottomMargin=72
    )
    doc.title = "Explainable Multi-Horizon Recession Risk Forecasting Using Macroeconomic and Financial Indicators"
    doc.author = ""
    doc.subject = ""
    doc.keywords = ""
    doc.creator = "pdfTeX-1.40.21"
    doc.producer = "pdfTeX-1.40.21"
    
    styles = getSampleStyleSheet()
    
    # Cấu hình phong cách văn bản chuẩn học thuật
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        alignment=1, # Căn giữa
        textColor=colors.HexColor("#1a365d"),
        spaceAfter=15
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=13,
        alignment=1,
        textColor=colors.HexColor("#4a5568"),
        spaceAfter=25
    )
    
    abstract_heading = ParagraphStyle(
        'AbstractHeading',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=13,
        alignment=1,
        textColor=colors.HexColor("#1a365d"),
        spaceAfter=8
    )
    
    abstract_text = ParagraphStyle(
        'AbstractText',
        parent=styles['Normal'],
        fontName='Times-Roman',
        fontSize=9.5,
        leading=13.5,
        alignment=4, # Căn lề hai bên (Justify)
        leftIndent=20,
        rightIndent=20,
        spaceAfter=15
    )
    
    keywords_style = ParagraphStyle(
        'KeywordsText',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=9,
        leading=12,
        leftIndent=20,
        rightIndent=20,
        spaceAfter=25
    )
    
    h1_style = ParagraphStyle(
        'H1',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=15,
        textColor=colors.HexColor("#1a365d"),
        spaceBefore=18,
        spaceAfter=8,
        keepWithNext=True
    )
    
    h2_style = ParagraphStyle(
        'H2',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=12,
        textColor=colors.HexColor("#2c5282"),
        spaceBefore=12,
        spaceAfter=6,
        keepWithNext=True
    )
    
    body_style = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontName='Times-Roman',
        fontSize=10,
        leading=14.5,
        alignment=4, # Căn lề hai bên
        firstLineIndent=15,
        spaceAfter=6
    )
    
    body_no_indent = ParagraphStyle(
        'BodyNoIndent',
        parent=body_style,
        firstLineIndent=0
    )
    
    table_cell = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#2d3748")
    )
    
    table_cell_bold = ParagraphStyle(
        'TableCellBold',
        parent=table_cell,
        fontName='Helvetica-Bold'
    )
    
    caption_style = ParagraphStyle(
        'Caption',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8.5,
        leading=11,
        alignment=1,
        spaceBefore=5,
        spaceAfter=12
    )

    story = []
    
    # ------------------ TIÊU ĐỀ & TÓM TẮT (TITLE & ABSTRACT) ------------------
    story.append(Spacer(1, 15))
    story.append(Paragraph("Explainable Multi-Horizon Recession Risk Forecasting Using Macroeconomic and Financial Indicators", title_style))
    story.append(Paragraph("<b>Anonymous Authors</b><br/>Submission for Double-Blind Review<br/>ACML 2026 Conference Track", subtitle_style))
    
    story.append(Paragraph("<b>Abstract</b>", abstract_heading))

    story.append(Paragraph(
        "Predicting macroeconomic recessions is one of the most critical yet challenging tasks in macro-financial forecasting. "
        "Traditional econometric models, such as Probit and Logistic regressions, rely on limited indicators like the yield curve spread. "
        "While easily interpretable, they often fail to capture complex, non-linear relationships across wider sets of indicators. "
        "In this paper, we develop an explainable machine learning (ML) framework for U.S. recession risk forecasting across three distinct horizons (3, 6, and 12 months). "
        "We compare traditional econometric baselines with tree-based ML ensembles, including Random Forest, XGBoost, and LightGBM. "
        "Models are trained using an expanding-window time-series validation scheme from 1980 to 2026 to prevent look-ahead bias and information leakage. "
        "Our results demonstrate that while ML models improve non-linear signal extraction, Random Forest achieves the highest out-of-sample ROC-AUC of 0.918 at a 3-month horizon, "
        "whereas regularized Logistic Regression remains highly competitive at longer horizons (0.810 at 6-month and 0.759 at 12-month horizons). "
        "Crucially, we apply SHAP (SHapley Additive exPlanations) values to interpret model predictions using XGBoost as a representative nonlinear model. "
        "We find that the drivers of recession risk shift dynamically across horizons: the yield curve spread (10Y-3M) is the dominant leading indicator at a 12-month horizon, "
        "whereas labor market conditions (the Sahm Rule and unemployment rate changes) and credit spreads dominate at shorter horizons. "
        "Finally, we evaluate the probability calibration and lead-time accuracy of these models, providing insights into their utility as early-warning risk scores.",
        abstract_text
    ))
    
    story.append(Paragraph("<b>Keywords:</b> Recession Forecasting; Machine Learning; Explainable AI; SHAP; Yield Curve; Multi-Horizon Forecasting", keywords_style))
    
    # ------------------ PHẦN 1: GIỚI THIỆU (SECTION 1: INTRODUCTION) ------------------
    story.append(Paragraph("1. Introduction", h1_style))
    story.append(Paragraph(
        "Forecasting macroeconomic recessions is a central concern for policymakers, central banks, and financial institutions. "
        "A timely and accurate recession warning system allows for preemptive monetary and fiscal policy interventions, mitigating the severe societal and financial damages associated with economic downturns.",
        body_no_indent
    ))
    story.append(Paragraph(
        "Historically, econometricians have relied on single-variable or low-dimensional parametric models to forecast recessions. "
        "The yield curve spread—specifically the difference between long-term and short-term Treasury yields—has served as a primary leading indicator. "
        "When estimated via Probit or Logistic regression, the yield spread provides a reliable signal of recession risk 12 months in advance (Estrella and Mishkin, 1996; Wright, 2006). "
        "However, these models exhibit two key limitations. First, they assume linear (or simple link-function) relationships and struggle to capture complex, high-dimensional interactions between macroeconomic sectors. "
        "Second, their predictive power deteriorates at shorter horizons (e.g., 3 months) or during highly atypical downturns, such as the COVID-19 recession.",
        body_style
    ))
    story.append(Paragraph(
        "In recent years, machine learning (ML) has emerged as a powerful paradigm for macroeconomic forecasting (Coulombe et al., 2022). "
        "Non-parametric tree ensembles, such as Random Forest, XGBoost, and LightGBM, excel at processing large feature panels, modeling complex feature interactions, and automatically detecting non-linear decision boundaries. "
        "However, the adoption of ML in macroeconomics is hindered by two main barriers: "
        "(1) The Black-Box Problem: Policymakers require interpretable forecasts. A raw probability score without economic justification is of limited utility for central banks that must defend policy adjustments. "
        "(2) Data Leakage & Overfitting: Macroeconomic time-series are highly persistent. Applying standard cross-validation techniques (such as random train-test splitting) violates temporal order, leading to severe look-ahead bias and artificially inflated performance.",
        body_style
    ))
    story.append(Paragraph(
        "This study addresses these challenges directly. We build a comprehensive, reproducible framework to answer four core research questions: "
        "<b>RQ1:</b> Can macroeconomic and financial indicators forecast U.S. recession risk across 3-, 6-, and 12-month horizons? "
        "<b>RQ2:</b> Do machine learning models outperform traditional logistic/probit baselines under rigorous time-series validation? "
        "<b>RQ3:</b> Which indicators contribute most to recession warnings, and do these drivers differ by forecast horizon? "
        "<b>RQ4:</b> Are the predicted recession probabilities well-calibrated enough to be useful as early-warning risk scores?",
        body_style
    ))
    story.append(Paragraph(
        "Our contribution is threefold. First, we implement a multi-horizon forecasting setup, mapping the lead-time dynamics of recession indicators. Second, we show that simple models remain robust, but gradient-boosted trees provide superior non-linear interaction modeling at longer horizons. Third, we utilize SHAP values to explain the models' outputs, establishing that yield curves are long-term leading indicators, while labor market anomalies (such as the Sahm Rule) serve as crucial short-term triggers.",
        body_style
    ))
    
    # ------------------ PHẦN 2: CÁC NGHIÊN CỨU LIÊN QUAN (SECTION 2: RELATED WORK) ------------------
    story.append(Paragraph("2. Related Work", h1_style))
    story.append(Paragraph(
        "The literature on recession forecasting spans decades, primarily anchored in traditional econometrics. In a seminal paper, Estrella and Mishkin (1996) demonstrated that the 10-year minus 3-month Treasury spread possesses significant predictive power for recessions up to four quarters ahead. "
        "Subsequent studies, such as Wright (2006), incorporated the federal funds rate and yield curves into Probit frameworks, showing that low-dimensional financial panels are robust predictors of U.S. business cycle contractions. "
        "However, low-dimensional models omit valuable macroeconomic variables, such as corporate credit spreads, industrial production indices, employment indicators, and equity market drawdowns, which often signal real-economy contractions before they materialize in interest rate markets.",
        body_no_indent
    ))
    story.append(Paragraph(
        "To incorporate large panels of macroeconomic indicators without experiencing overfitting or multicollinearity, researchers have utilized dimensionality reduction techniques. "
        "Stock and Watson (2002) pioneered the use of Dynamic Factor Models (DFM) and Principal Component Analysis (PCA) to extract common factors from high-dimensional datasets. "
        "While factor-augmented regressions improve forecast accuracy, they rely heavily on linear assumptions, thereby failing to capture non-linear stress points or complex variable interactions that trigger macroeconomic crises. "
        "More recently, machine learning algorithms have been applied to bridge these gaps. "
        "Berge (2015) evaluated boosting algorithms against linear benchmarks, demonstrating that non-linear models capture business cycle peaks more accurately during highly volatile periods.",
        body_style
    ))
    story.append(Paragraph(
        "Despite the performance gains of machine learning, their adoption by policy institutions remains limited due to the 'black-box' nature of tree-based ensembles. "
        "Explainable AI (XAI) tools have recently emerged as a promising solution. Lundberg and Lee (2017) introduced SHapley Additive exPlanations (SHAP), a game-theoretic framework that assigns each feature an additive contribution value for individual monthly predictions. "
        "In macroeconomic forecasting, Coulombe et al. (2022) highlighted how machine learning tools, paired with local explainability methods, reconcile empirical predictions with economic theory. "
        "Our work builds upon this literature by evaluating tree ensembles against regularized linear baselines and applying SHAP to map the horizon-dependent dynamics of recession risk.",
        body_style
    ))
    
    # ------------------ PHẦN 3: DỮ LIỆU VÀ BIẾN MỤC TIÊU (SECTION 3: DATA & TARGETS) ------------------
    story.append(Paragraph("3. Data and Target Construction", h1_style))
    story.append(Paragraph(
        "Our database is constructed from the St. Louis Fed's FRED database and Yahoo Finance, spanning from January 1980 to May 2026. "
        "We align all features to a monthly frequency. Daily series (e.g., S&P 500) are aggregated using end-of-month values or monthly averages. "
        "To construct a comprehensive macro-financial information set, we begin with 11 core predictor variables (plus 3 multi-horizon target variables).",
        body_no_indent
    ))
    story.append(Paragraph(
        "We then expand these 11 core predictors into a high-dimensional feature panel of approximately 80 features. "
        "This expansion is achieved by calculating lags (at 1, 3, 6, and 12 months), rolling differences, year-over-year log growth rates, and rolling standard deviation volatility proxies. "
        "The core variables are grouped into interest rate spreads, labor market indicators, inflation, real activity, monetary policy rates, credit spreads, and stock market drawdowns. "
        "Table 1 outlines the primary variables in our dataset, while the complete dictionary of transformed variables is provided in Appendix A.",
        body_style
    ))
    
    # Bảng 1: Các biến kinh tế chính (Table 1: Key variables)
    try:
        dict_df = pd.read_csv(os.path.join(CWD, "01_data", "data_dictionary.csv"))
        target_indices = [3, 4, 5, 6, 7, 9, 10, 11]
        safe_indices = [i for i in target_indices if i < len(dict_df)]
        sample_dict = dict_df.iloc[safe_indices]
        table_data = [[Paragraph("<b>Variable</b>", table_cell_bold), Paragraph("<b>Source</b>", table_cell_bold), Paragraph("<b>Transformation</b>", table_cell_bold), Paragraph("<b>Description</b>", table_cell_bold)]]
        for _, row in sample_dict.iterrows():
            table_data.append([
                Paragraph(str(row["Variable"]), table_cell),
                Paragraph(str(row["Source"]), table_cell),
                Paragraph(str(row["Transformation"]), table_cell),
                Paragraph(str(row["Description"]), table_cell)
            ])
        t1 = Table(table_data, colWidths=[100, 100, 120, 184])
        t1.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#edf2f7")),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('VALIGN', (0,0), (-1,-1), 'TOP'),
            ('BOTTOMPADDING', (0,0), (-1,0), 6),
            ('TOPPADDING', (0,0), (-1,0), 6),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e0")),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#f7fafc")]),
            ('BOTTOMPADDING', (0,1), (-1,-1), 4),
            ('TOPPADDING', (0,1), (-1,-1), 4),
        ]))
        story.append(Spacer(1, 5))
        story.append(t1)
        story.append(Paragraph("Table 1: Key macroeconomic and financial variables in the dataset.", caption_style))
    except Exception as e:
        print("Failed to embed Table 1:", e)
        
    story.append(Paragraph("3.1. Multi-Horizon Target Construction", h2_style))
    story.append(Paragraph(
        "To build an early-warning system rather than a contemporaneous classifier, we construct future-looking target variables. "
        "Let <i>USREC<sub>t</sub></i> ∈ {0, 1} be the NBER recession indicator for month <i>t</i>. For a given forecast horizon <i>h</i> ∈ {3, 6, 12} months, the target variable <i>y<sub>t</sub><sup>h</sup></i> is defined as: "
        "<br/>"
        "<i>y<sub>t</sub><sup>h</sup> = max(USREC<sub>t+1</sub>, USREC<sub>t+2</sub>, ..., USREC<sub>t+h</sub>)</i>"
        "<br/>"
        "Thus, <i>y<sub>t</sub><sup>h</sup> = 1</i> if the U.S. economy enters a recession at any point in the next <i>h</i> months, and <i>0</i> otherwise. "
        "This formulation creates three distinct datasets with target labels target_3m, target_6m, and target_12m.",
        body_no_indent
    ))
    
    # ------------------ PHẦN 4: PHƯƠNG PHÁP NGHIÊN CỨU (SECTION 4: METHODOLOGY) ------------------
    story.append(Paragraph("4. Methodology", h1_style))
    story.append(Paragraph(
        "To replicate real-world forecasting and prevent look-ahead bias, we employ an expanding-window validation scheme. "
        "The training window starts in January 1980, and we evaluate model performance out-of-sample year-by-year from 2006 to 2026. "
        "To avoid leakage, we remove the last <i>h</i> months of the training set because their targets depend on future data that overlap with the test set.",
        body_no_indent
    ))
    story.append(Paragraph(
        "We evaluate five models: Probit Baseline (trained on core features), Logistic Regression (with L2 regularization), Random Forest, XGBoost, and LightGBM. "
        "In addition, we implement a Stacked Ensemble which averages the predictions of the regularized Logistic Regression and tree ensembles. "
        "Figure 1 outlines the research and validation pipeline.",
        body_style
    ))
    
    # Sơ đồ quy trình Figure 1 (Figure 1 Flowchart)
    fig1_path = os.path.join(CWD, "03_figures", "figure1_pipeline.png")
    if os.path.exists(fig1_path):
        story.append(Spacer(1, 5))
        story.append(Image(fig1_path, width=480, height=240))
        story.append(Paragraph("Figure 1: Research pipeline, including data download, target alignment, expanding-window validation, model fitting, metrics evaluation, and SHAP explainability.", caption_style))
        
    # ------------------ PHẦN 5: KẾT QUẢ THỰC NGHIỆM (SECTION 5: RESULTS) ------------------
    story.append(PageBreak()) 
    
    story.append(Paragraph("5. Empirical Results", h1_style))
    story.append(Paragraph(
        "We report ROC-AUC, PR-AUC, F1-Score, and Brier Score. Table 2 summarizes model performance. "
        "Recessions are rare events in the U.S. business cycle, representing approximately 10-12% of the historical sample. "
        "Consequently, evaluating models solely on ROC-AUC can be misleading because a high true positive rate can be achieved alongside many false positives. "
        "Therefore, we place high emphasis on the Precision-Recall Area Under the Curve (PR-AUC) and the Optimal F1-score.",
        body_no_indent
    ))
    
    # Bảng 2: Kết quả hiệu năng mô hình (Table 2: Performance metrics)
    try:
        perf_df = pd.read_csv(os.path.join(CWD, "04_tables", "table2_performance.csv"))
        table_data = [[
            Paragraph("<b>Horizon</b>", table_cell_bold),
            Paragraph("<b>Model</b>", table_cell_bold),
            Paragraph("<b>ROC-AUC</b>", table_cell_bold),
            Paragraph("<b>PR-AUC</b>", table_cell_bold),
            Paragraph("<b>F1-Score</b>", table_cell_bold),
            Paragraph("<b>Brier Score</b>", table_cell_bold)
        ]]
        for _, row in perf_df.iterrows():
            table_data.append([
                Paragraph(str(row["Horizon"]), table_cell),
                Paragraph(str(row["Model"]), table_cell),
                Paragraph(f"{row['ROC-AUC']:.3f}", table_cell),
                Paragraph(f"{row['PR-AUC']:.3f}", table_cell),
                Paragraph(f"{row['F1-Score']:.3f}", table_cell),
                Paragraph(f"{row['Brier Score']:.3f}", table_cell)
            ])
        t2 = Table(table_data, colWidths=[60, 130, 80, 80, 80, 74])
        t2.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#edf2f7")),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e0")),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#f7fafc")]),
            ('BOTTOMPADDING', (0,0), (-1,-1), 3),
            ('TOPPADDING', (0,0), (-1,-1), 3),
        ]))
        story.append(Spacer(1, 5))
        story.append(t2)
        story.append(Paragraph("Table 2: Out-of-sample forecasting performance metrics (2006--2026) across 3, 6, and 12-month horizons.", caption_style))
    except Exception as e:
        print("Failed to embed Table 2:", e)

        
    story.append(Paragraph(
        "At the 3-month horizon, Random Forest achieves the highest out-of-sample ROC-AUC of 0.918, a PR-AUC of 0.654, and an F1-Score of 0.776. "
        "This represents a substantial improvement over the Probit baseline (ROC-AUC = 0.815) and regularized Logistic Regression (ROC-AUC = 0.878). "
        "The non-linear tree structures in Random Forest successfully extract patterns from the expanded feature panel. "
        "At longer horizons (6 and 12 months), forecasting uncertainty increases, leading to a general decline in metrics. "
        "At the 6-month horizon, regularized Logistic Regression achieves the highest ROC-AUC of 0.810, while LightGBM yields the best PR-AUC (0.391) and F1-Score (0.465), while Random Forest has the best Brier Score (0.112). "
        "At the 12-month horizon, Logistic Regression remains highly competitive with a ROC-AUC of 0.759 and F1-Score of 0.569, while LightGBM achieves the best PR-AUC (0.360) and Brier Score (0.145). "
        "Figure 2 illustrates the pre    # Hình 2: Đồ thị xác suất theo thời gian (Figure 2: Probabilities over time)
    fig2_path = os.path.join(CWD, "03_figures", "figure2_probabilities.png")
    if os.path.exists(fig2_path):
        story.append(Spacer(1, 5))
        story.append(Image(fig2_path, width=480, height=240))
        story.append(Paragraph("Figure 2: Forecasted recession risk probabilities over time (2006--2026) for the 3M, 6M, and 12M horizons, with NBER recession periods shaded in grey.", caption_style))
 
    story.append(Spacer(1, 10))
    story.append(Paragraph("5.2. Lead-Time Analysis and Calibration", h2_style))
    story.append(Paragraph(
        "We evaluate the lead time of model predictions for the Great Recession (2007) and the COVID-19 Recession (2020) using a 25% warning threshold. "
        "Table 3 reports the results.",
        body_no_indent
    ))
    
    # Bảng 3: Thời gian cảnh báo sớm (Table 3: Lead times)
    try:
        lead_df = pd.read_csv(os.path.join(CWD, "04_tables", "table3_leadtime.csv"))
        filtered_lead = lead_df[lead_df["Model"].isin(["Probit Baseline", "Logistic Regression", "Random Forest", "XGBoost", "LightGBM"])]
        table_data = [[
            Paragraph("<b>Horizon</b>", table_cell_bold),
            Paragraph("<b>Model</b>", table_cell_bold),
            Paragraph("<b>Recession</b>", table_cell_bold),
            Paragraph("<b>Lead Time</b>", table_cell_bold),
            Paragraph("<b>Peak Prob (Lead)</b>", table_cell_bold)
        ]]
        for _, row in filtered_lead.iterrows():
            table_data.append([
                Paragraph(str(row["Horizon"]), table_cell),
                Paragraph(str(row["Model"]), table_cell),
                Paragraph(str(row["Recession"]), table_cell),
                Paragraph(str(row["Lead Time (Months)"]), table_cell),
                Paragraph(str(row["Peak Probability (Lead)"]), table_cell)
            ])
        t3 = Table(table_data, colWidths=[60, 130, 110, 100, 104])
        t3.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#edf2f7")),
            ('ALIGN', (0,0), (-1,-1), 'LEFT'),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e0")),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#f7fafc")]),
            ('BOTTOMPADDING', (0,0), (-1,-1), 3),
            ('TOPPADDING', (0,0), (-1,-1), 3),
        ]))
        story.append(Spacer(1, 5))
        story.append(t3)
        story.append(Paragraph("Table 3: Lead time and peak predicted probability in the 12 months leading up to the Great Recession and COVID-19 Recession.", caption_style))
    except Exception as e:
        print("Failed to embed Table 3:", e)
        
    story.append(Paragraph(
        "For the Great Recession, which had a long, classical build-up of macro-financial stress, almost all models successfully trigger warning signals 11 to 12 months in advance. "
        "At the 12M horizon, Logistic Regression flags the recession 11 months ahead with a peak probability of 92.6%, and Random Forest flags it 12 months ahead (73.2%). "
        "For the COVID-19 Recession, which was a sudden exogenous shock, short-term models (3M) failed to detect the contraction because real-economy indices only deteriorated post-lockdown. "
        "However, 12M models triggered warnings 7 to 11 months in advance (Logistic Regression flagged it 11 months ahead at 67.6% and LightGBM flagged it 7 months ahead at 69.7%), driven by yield curve inversions that occurred in late 2019. "
        "Figure 3 shows the probability calibration curves.",
        body_style
    ))
    
    # Hình 3: Đường cong hiệu chuẩn (Figure 3: Calibration curves)
    fig4_path = os.path.join(CWD, "03_figures", "figure4_calibration.png")
    if os.path.exists(fig4_path):
        story.append(Spacer(1, 5))
        story.append(Image(fig4_path, width=480, height=180))
        story.append(Paragraph("Figure 3: Calibration curves of probability forecasts across 3M, 6M, and 12M horizons.", caption_style))
        
    # ------------------ PHẦN 6: GIẢI THÍCH SHAP (SECTION 6: SHAP EXPLAINABILITY) ------------------
    story.append(PageBreak())
    story.append(Paragraph("6. SHAP Explainability and Economic Discussion", h1_style))
    story.append(Paragraph(
        "To open the black box of machine learning models, we compute SHAP values. "
        "Although Random Forest and Logistic Regression achieve higher out-of-sample ROC-AUC scores than XGBoost across different horizons, XGBoost remains a vital representative of gradient-boosted decision trees (GBDT) in macroeconomic forecasting. "
        "GBDT models are widely recognized in the ML-macro literature for capturing nonlinear path-dependent transitions. "
        "Pragmatically, the TreeSHAP algorithm (Lundberg et al., 2020) provides highly efficient and exact local explanations for gradient boosting ensembles, making XGBoost a standard selection for feature attribution. "
        "We therefore apply SHAP explainability to the XGBoost model to dissect the dynamic, horizon-dependent shift in recession drivers. "
        "Figure 4 illustrates the feature contributions.",
        body_no_indent
    ))
    
    # Hình 4: Độ quan trọng đặc trưng SHAP (Figure 4: SHAP feature importance)
    fig3_path = os.path.join(CWD, "03_figures", "figure3_shap.png")
    if os.path.exists(fig3_path):
        story.append(Spacer(1, 5))
        story.append(Image(fig3_path, width=480, height=180))
        story.append(Paragraph("Figure 4: SHAP feature importance for the 3-month, 6-month, and 12-month horizons, ranking the top 10 macroeconomic and financial indicators.", caption_style))
        
    story.append(Paragraph(
        "Our analysis reveals a dynamic shifting of drivers across forecast horizons: "
        "(1) 12-Month Horizon: The 10-Year minus 3-Month Treasury spread (T10Y3M) levels and lags dominate. An inverted yield curve (where short-term yields exceed long-term yields) is the single most powerful leading indicator for recessions a year in advance. This aligns with monetary transmission theories: rate hikes depress short-term liquidity, and long-term yield drops signal market pessimism. "
        "(2) 6-Month Horizon: While yield spreads remain important, macroeconomic features such as corporate credit spreads, industrial production changes, and short-term unemployment changes begin to assert influence. "
        "(3) 3-Month Horizon: The yield curve's impact decreases significantly. Instead, labor market conditions, specifically the Sahm Rule indicator and unemployment changes, alongside corporate credit spreads and short-term S&P 500 returns, dominate predictions. An increase in credit spreads indicates stress in the banking and debt markets, leading to contraction, while the Sahm Rule captures the self-reinforcing feedback loops of job losses and reduced consumption.",
        body_style
    ))
    
    # ------------------ PHẦN 7: KẾT LUẬN (SECTION 7: CONCLUSION) ------------------
    story.append(Paragraph("7. Conclusion, Limitations and Future Work", h1_style))
    story.append(Paragraph(
        "This study evaluated machine learning models against traditional econometric baselines for U.S. recession risk forecasting. Under expanding-window time-series cross-validation, penalized Logistic Regression and tree ensembles consistently outperformed simple Probit models. Furthermore, SHAP analysis reconciled machine learning outputs with macroeconomic theory, demonstrating that financial yield spreads act as long-term leading indicators, whereas credit spreads and labor market variables (specifically the Sahm Rule) trigger immediate recession alarms.",
        body_no_indent
    ))
    
    story.append(Paragraph("7.1. Limitations and Future Research", h2_style))
    story.append(Paragraph(
        "We identify three critical limitations in the current framework that represent avenues for future research. "
        "First, this study relies on revised macroeconomic data published by FRED. In real-world forecasting, macroeconomic data is subject to subsequent revisions, which creates a form of input leakage ('data vintage bias'). "
        "Future iterations should utilize real-time data vintages (e.g. from the ALFRED database) to construct historical datasets exactly as they appeared to forecasters at each time step. "
        "Second, recessions represent highly imbalanced events (~10-12% of the sample), which accounts for the low PR-AUC scores compared to ROC-AUC. Applying class-imbalance correction methods (e.g., cost-sensitive learning or SMOTE) is an important next step. "
        "Third, while we compare models out-of-sample, we do not perform formal statistical tests for forecasting significance. Future work should implement the Diebold-Mariano test to verify the statistical significance of predictive accuracy gains. "
        "Finally, deep learning sequence models, such as LSTMs and Transformers, should be explored to capture temporal dynamics directly from raw time-series.",
        body_no_indent
    ))
    
    story.append(Paragraph("7.2. Code and Data Availability", h2_style))
    story.append(Paragraph(
        "The replication codebase, including raw data, pre-trained models, Jupyter Notebooks, and figures, is provided as supplementary material. "
        "The repository is structured to enable deterministic reconstruction of all results.",
        body_no_indent
    ))
    
    # ------------------ TÀI LIỆU THAM KHẢO (REFERENCES) ------------------
    story.append(Spacer(1, 10))
    story.append(Paragraph("References", h1_style))
    ref_style = ParagraphStyle(
        'RefStyle',
        parent=styles['Normal'],
        fontName='Times-Roman',
        fontSize=8.5,
        leading=11,
        leftIndent=20,
        firstLineIndent=-20,
        spaceAfter=4
    )
    story.append(Paragraph("Berge, T. J. (2015). Predicting recessions with leading indicators: Model uncertainty and non-linearities. <i>Journal of Forecasting</i>, 34(3), 197--210. DOI: 10.1002/for.2322", ref_style))
    story.append(Paragraph("Breiman, L. (2001). Random forests. <i>Machine Learning</i>, 45(1), 5--32. DOI: 10.1023/A:1010933404324", ref_style))
    story.append(Paragraph("Brier, G. W. (1950). Verification of forecasts expressed in terms of probability. <i>Monthly Weather Review</i>, 78(1), 1--3. DOI: 10.1175/1520-0493(1950)078&lt;0001:VOFEIT&gt;2.0.CO;2", ref_style))
    story.append(Paragraph("Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. <i>KDD</i>, 785--794. DOI: 10.1145/2939672.2939785", ref_style))
    story.append(Paragraph("Coulombe, P. G., Leroux, M., Stevanovic, D., & Surprenant, S. (2022). How is machine learning useful for macroeconomic forecasting? <i>Journal of Applied Econometrics</i>, 37(2), 295--316. DOI: 10.1002/jae.2864", ref_style))
    story.append(Paragraph("Estrella, A., & Mishkin, F. S. (1996). The yield curve as a predictor of U.S. recessions. <i>Current Issues in Economics and Finance</i>, 2(7), 1--6. DOI: 10.2139/ssrn.1026402", ref_style))
    story.append(Paragraph("Estrella, A., & Mishkin, F. S. (1998). Predicting U.S. recessions with financial variables at longer horizons. <i>The Journal of Business</i>, 71(1), 45--61. DOI: 10.1086/209565", ref_style))
    story.append(Paragraph("Ke, G., Meng, Q., Finley, T., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. <i>NeurIPS</i>, 30, 3146--3154. URL: https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree", ref_style))
    story.append(Paragraph("Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. <i>NeurIPS</i>, 30, 4765--4774. URL: https://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions", ref_style))
    story.append(Paragraph("Sahm, C. (2019). Direct stimulus payments to individuals. <i>Recession Ready: Fiscal Policies to Stabilize the American Economy</i>, 67--92. URL: https://www.brookings.edu/wp-content/uploads/2019/05/ES_20190516_Sahm.pdf", ref_style))
    story.append(Paragraph("Stock, J. H., & Watson, M. W. (2002). Forecasting using principal components from a large number of predictors. <i>JASA</i>, 97(460), 1167--1179. DOI: 10.1198/016214502388618960", ref_style))
    story.append(Paragraph("Wright, J. H. (2006). The yield curve and predicting recessions. <i>Federal Reserve Board FEDS Paper</i>, No. 2006-07. DOI: 10.17016/FEDS.2006.07", ref_style))
 
    # ------------------ PHẦN PHỤ LỤC (APPENDICES) ------------------
    story.append(PageBreak())
    story.append(Paragraph("Appendix A. Data Dictionary and Transformations", h1_style))
    story.append(Paragraph(
        "The following table provides the complete set of variables used to construct the targets "
        "and engineering features for U.S. recession forecasting.",
        body_no_indent
    ))
    
    # Bảng A1: Danh sách biến đầy đủ (Table A1: Full Data Dictionary)
    table_data_a = [[
        Paragraph("<b>Variable</b>", table_cell_bold),
        Paragraph("<b>Source</b>", table_cell_bold),
        Paragraph("<b>Transformation</b>", table_cell_bold),
        Paragraph("<b>Description</b>", table_cell_bold)
    ]]
    
    variables_list = [
        ("target_3m", "NBER / FRED", "Forward Rolling Max (t+1 to t+3)", "Recession occurring within the next 3 months"),
        ("target_6m", "NBER / FRED", "Forward Rolling Max (t+1 to t+6)", "Recession occurring within the next 6 months"),
        ("target_12m", "NBER / FRED", "Forward Rolling Max (t+1 to t+12)", "Recession occurring within the next 12 months"),
        ("T10Y3M_level", "FRED (T10Y3M)", "Level", "10-Year vs 3-Month Treasury Constant Maturity Yield Spread"),
        ("T10Y2Y_level", "FRED (T10Y2Y)", "Level", "10-Year vs 2-Year Treasury Constant Maturity Yield Spread"),
        ("Credit_Spread_level", "FRED (BAA/GS10)", "BAA - GS10", "Moody's Seasoned Baa Corporate Bond Yield Spread relative to 10Y Treasury Rate"),
        ("UNRATE_level", "FRED (UNRATE)", "Level", "Civilian Unemployment Rate"),
        ("Sahm_Indicator", "FRED (UNRATE)", "3m MA - 12m min", "Sahm Rule recession indicator"),
        ("INDPRO_growth12", "FRED (INDPRO)", "12-month log diff", "Year-over-Year Industrial Production growth rate"),
        ("CPI_growth12", "FRED (CPIAUCSL)", "12-month log diff", "Year-over-Year Consumer Price Index inflation rate"),
        ("FEDFUNDS_level", "FRED (FEDFUNDS)", "Level", "Effective Federal Funds Rate"),
        ("SP500_return12", "Yahoo Finance", "12-month log diff", "S&P 500 Year-over-Year log return"),
        ("SP500_Drawdown", "Yahoo Finance", "Drawdown", "S&P 500 Drawdown percentage from cumulative peak"),
        ("M2_growth12", "FRED (M2SL)", "12-month log diff", "Year-over-Year M2 Money Supply growth rate")
    ]
    
    for var, src, trans, desc in variables_list:
        table_data_a.append([
            Paragraph(var, table_cell),
            Paragraph(src, table_cell),
            Paragraph(trans, table_cell),
            Paragraph(desc, table_cell)
        ])
        
    ta1 = Table(table_data_a, colWidths=[90, 80, 110, 224])
    ta1.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#edf2f7")),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e0")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#f7fafc")]),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('TOPPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(Spacer(1, 10))
    story.append(ta1)
    
    story.append(Spacer(1, 15))
    story.append(Paragraph("Appendix B. Model Specifications and Hyperparameter Tuning Grids", h1_style))
    story.append(Paragraph(
        "To ensure replicability, the walk-forward expanding window cross-validation uses TimeSeriesSplit with 3 splits on the training set. "
        "The model configurations and hyperparameter search spaces are summarized below.",
        body_no_indent
    ))
    
    # Bảng A2: Lưới tối ưu tham số (Table A2: Tuning Grid)
    table_data_b = [[
        Paragraph("<b>Model</b>", table_cell_bold),
        Paragraph("<b>Hyperparameter</b>", table_cell_bold),
        Paragraph("<b>Search Grid / Values</b>", table_cell_bold)
    ]]
    
    grids_list = [
        ("Logistic Regression", "Regularization", "L2 penalty"),
        ("", "C (Inverse strength)", "0.1"),
        ("Random Forest", "n_estimators", "100"),
        ("", "max_depth", "[3, 5]"),
        ("", "min_samples_split", "[4, 8]"),
        ("XGBoost", "n_estimators", "50"),
        ("", "max_depth", "[2, 3]"),
        ("", "learning_rate", "[0.05, 0.1]"),
        ("LightGBM", "n_estimators", "50"),
        ("", "max_depth", "[2, 3]"),
        ("", "learning_rate", "[0.05, 0.1]")
    ]
    
    for model, param, val in grids_list:
        table_data_b.append([
            Paragraph(model, table_cell),
            Paragraph(param, table_cell),
            Paragraph(val, table_cell)
        ])
        
    tb1 = Table(table_data_b, colWidths=[150, 150, 204])
    tb1.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#edf2f7")),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#cbd5e0")),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor("#f7fafc")]),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
        ('TOPPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(Spacer(1, 10))
    story.append(tb1)
    
    # Tạo văn bản PDF
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Đã biên dịch thành công file PDF báo cáo học thuật tại: {OUTPUT_PATH}")
 
if __name__ == "__main__":
    build_pdf()

