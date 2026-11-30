"""Generate the submission report from verified saved results; no model fitting."""
from pathlib import Path
import csv,json
import numpy as np
from xml.sax.saxutils import escape
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,HRFlowable
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_LEFT
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'Real_Estate_Price_Prediction_Report.pdf'
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
pdfmetrics.registerFont(TTFont('ReportSans',str(ROOT/'docs/report_fonts/Carlito-Regular.ttf')))
pdfmetrics.registerFont(TTFont('ReportBold',str(ROOT/'docs/report_fonts/Carlito-Bold.ttf')))
pdfmetrics.registerFontFamily('ReportSans',normal='ReportSans',bold='ReportBold',italic='ReportSans',boldItalic='ReportBold')
styles=getSampleStyleSheet();styles.add(ParagraphStyle(name='BodyReport',fontName='ReportSans',fontSize=11,leading=14.5,spaceAfter=9,textColor=colors.black))
styles.add(ParagraphStyle(name='SmallReport',fontName='ReportSans',fontSize=9,leading=11,spaceAfter=6))
for key in ['Title','Heading1','Heading2']:styles[key].fontName='ReportBold'
styles['Title'].fontSize=28;styles['Title'].leading=32;styles['Title'].alignment=TA_LEFT
styles['Heading1'].fontSize=20;styles['Heading1'].leading=24
styles['Heading2'].fontSize=15;styles['Heading2'].leading=18
for key in ['Title','Heading1','Heading2']:styles[key].textColor=colors.black
styles.add(ParagraphStyle(name='Team',fontName='ReportBold',fontSize=10.5,leading=15,spaceAfter=3))
styles.add(ParagraphStyle(name='BulletReport',parent=styles['BodyReport'],leftIndent=12,firstLineIndent=0,bulletIndent=0,spaceAfter=7))
story=[];source=[]
def text(s,style='BodyReport'):
 s=s.replace('—',' - ').replace('–','-')
 story.append(Paragraph(escape(s),styles[style]));source.append(s+'\n')
def bullets(*items):
 source.append('\n')
 for item in items:
  item=item.replace('—',' - ').replace('–','-')
  label,sep,body=item.partition(': ')
  content=('<b>'+escape(label)+':</b> '+escape(body)) if sep else escape(item)
  story.append(Paragraph(content,styles['BulletReport'],bulletText='•'))
  source.append('- '+item+'\n')
 source.append('\n')
section=0
def title(s):
 global section
 section+=1;text(f'{section}. {s}','Heading1')
def sub(s):text(s,'Heading2')
def table(headers,rows,widths=None):
 data=[[Paragraph(escape(str(v)),styles['SmallReport']) for v in row] for row in [headers,*rows]]
 for i,v in enumerate(headers):data[0][i]=Paragraph('<b>'+escape(v)+'</b>',styles['SmallReport'])
 t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT');t.setStyle(TableStyle([('LINEABOVE',(0,0),(-1,0),.5,colors.black),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.7,colors.black),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.white]),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),4)]));story.append(t);story.append(Spacer(1,10))
 source.append('| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)+'\n')
def picture(path,width,height):
 source.append(f'![{Path(path).stem}]({Path(path).relative_to("reports")})\n')
 image=Image(str(ROOT/path));factor=min(width/image.imageWidth,height/image.imageHeight);image.drawWidth=image.imageWidth*factor;image.drawHeight=image.imageHeight*factor;story.append(image)
def page():story.append(PageBreak());source.append('\n---\n')
def gbp(n):return ('-£' if float(n)<0 else '£')+f'{abs(float(n)):,.0f}'
def read_rows(name):return list(csv.DictReader((ROOT/'reports/phase6'/name).open()))
evidence=json.loads((ROOT/'reports/phase6/submission_evidence.json').read_text())
model_names={'median':'Median','neighbourhood':'Historical neighbourhood','ols':'OLS','ridge':'Ridge','tree':'Decision Tree','forest':'Random Forest','adaboost':'AdaBoost','gradient_boosting':'Gradient Boosting','xgboost':'XGBoost','lightgbm':'LightGBM','catboost':'CatBoost'}
benchmark=list(csv.DictReader((ROOT/'reports/phase5/benchmark.csv').open()))
evaluation=json.loads((ROOT/'reports/phase6/evaluate.json').read_text())
percentiles=list(csv.DictReader((ROOT/'reports/phase6/price_percentile_errors.csv').open()))
text('Predicting Real Estate Prices','Title')
text('BT2024134 Vansh Desai  |  BT2024121 Parth Kapoor','Team')
text('IMT2024059 Atharva Jakhi  |  IMT2024064 Shaurya Singh','Team')
text('BT2024158 Dev Taggar','Team')
repository_url='https://github.com/vansh-desai-23/Real-Estate-Prediction'
story.append(Paragraph('Project repository: <link href="'+repository_url+'" color="#14558a">'+repository_url+'</link>',styles['SmallReport']))
source.append('[Project repository]('+repository_url+')\n')
story.append(Spacer(1,10));story.append(HRFlowable(width='100%',thickness=.6,color=colors.black));story.append(Spacer(1,12))
title('Introduction')
text('Property Atlas estimates the sale price of residential properties in England and Wales. We combine recorded property characteristics, earlier energy certificates and location data to examine how accurately machine learning can value a property at the time of sale.')
text('Each prediction uses features available under our start-of-sale-day information rules. Later sales and previously unseen districts provide separate tests of how well the model transfers beyond its training data.')
text('Mean Absolute Error (MAE) is the average size of the difference between a predicted price and the recorded sale price, ignoring whether the prediction is too high or too low. An MAE of £54,646 means an average absolute error of £54,646 per sale on that evaluation set. Lower is better. MAE is not a guaranteed error bound for an individual property.')
table(['Validation MAE','Future-sales MAE','Unseen-district MAE'],[[gbp(54646),gbp(70492),gbp(102257)]],[170,170,170])
text('Our benchmark contains 953,044 residential transactions, 94 input features and 292 encoded columns. Thirty-six final model configurations compare raw and log targets and original/PCA representations. Raw-price XGBoost achieves the lowest validation MAE and remains frozen for final evaluation.')
text('Our selected model reduces validation MAE by approximately 61% relative to the historical neighbourhood median. Errors increase on later sales and unseen districts, particularly among high-price properties. The results support historical valuation while identifying clear limits to temporal and geographic transfer.')
sub('Implemented scope')
text('We frame the task as historical sale-price regression. We compare median, historical neighbourhood and OLS baselines with Ridge, Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, LightGBM and CatBoost. Training-only PCA provides matched representation comparisons. Our selected additional analyses are A (feature analysis), C (model efficiency) and F (interpretability). A standalone Streamlit interface integrates the saved models.')
page();title('Data and exploratory analysis')
bullets(
 'Sources: UK Data Service study 857911 links HM Land Registry sales with domestic Energy Performance Certificates (EPCs). Normalized postcodes join the National Statistics Postcode Lookup.',
 'Available information: sales provide price, sale date, property type and tenure. EPCs add floor area, room counts, construction-age bands and energy characteristics. Geography adds postcode coordinates.',
 'Cleaning outcome: 22,449,587 linked records reduce to 10,722,890 eligible unique sales from 2008-2024. Missing prior certificates account for 11,208,804 exclusions. Other checks address stale certificates, house/flat conflicts, ambiguous identities and invalid chronology.')
picture('reports/phase3/figures/price_distributions.png',510,235)
text('Figure 1. Original-price and log-price distributions in the cleaned population. The final raw-price bin includes sales of £2 million and above.','SmallReport')
bullets(
 'Typical prices: the median is £225,000. The middle 50% of sales lie between £148,000 and £345,000.',
 'Skewness: a small number of expensive sales create a long right tail. Skewness falls from 21.27 for price to 0.30 for log-price, motivating both target formulations. We retain positive prices, including 847 extreme-price review flags.',
 'Missing measurements: habitable-room counts are missing in 27% of flats and 10% of terraced homes. This difference shows why missingness needs to be examined by property type.',
 'Related predictors: habitable and heated rooms correlate at 0.931. Energy-efficiency and environmental-impact scores correlate at 0.945. These overlaps motivate regularization, PCA and feature-removal checks.',
 'Coverage: these findings describe eligible linked sales, not the entire housing stock.')
page();title('Geographic price patterns')
picture('reports/phase3/figures/postcode_price_map.png',510,540)
text('Figure 2. Postcode median prices for 2021-2023. Coordinates represent postcode locations. Sparse postcode counts and pooled years limit interpretation. The colour scale is logarithmic.','SmallReport')
page();title('Preprocessing and evaluation design')
bullets(
 'Why sample: the eligible 2011-2023 population contains 9,539,515 sales. A roughly 10% sample makes the 36-variant benchmark and diagnostic refits computationally manageable while retaining a large modelling cohort.',
 'How selection works: we hash each property-group identifier together with a fixed seed string and retain groups whose hash has remainder zero when divided by ten. The same identifiers and pinned hashing implementation produce the same sample on rerun.',
 'Why group by property: every sale of a selected property stays in the sample. Sampling individual sale rows could discard parts of a property’s transaction history.',
 'What 10% means: the rule targets about one tenth of property groups, not an exact quota of transactions. It retains 953,044 sales, or 9.99% of the eligible population.',
 'Representativeness: coverage checks retain all years, all four property types, all nine English regions, Wales and broad price bands. This is not exact stratification, and some rare combinations remain absent.')
table(['Split','Sale period','Rows','Purpose'],[['Training','2011–2020','699,926','Preprocessing and model fitting'],['Validation','2021','87,487','Tuning and model selection'],['Temporal test','2022–2023','120,814','Future-sale performance'],['Geographic holdout','2011–2023','44,817','Unseen districts; 6,095 future rows for evaluation']],[100,95,65,250])
bullets(
 'Temporal holdout: we train on 2011-2020, choose model settings using 2021 and evaluate the frozen model on 2022-2023. Ordering by sale date prevents later outcomes from entering model fitting for earlier periods.',
 'Geographic holdout: a separate deterministic postcode-district hash reserves approximately 5% of districts. All their years are excluded from fitting. The 6,095 sales in 2022-2023 test transfer to both later dates and unfamiliar districts.',
 'Repeat sales: the temporal test permits known properties and shares 33,880 property groups with training. Geographic partitions share none. Separate seen/unseen property errors are reported later.',
 'Interpretation: final-test labels do not enter fitting or tuning. Earlier descriptive EDA includes future years, so the holdouts test model generalization without implying complete prior blindness to those distributions.')
page();title('Time structure and leakage controls')
sub('How temporal patterns are observed and represented')
bullets(
 'Observation: we examine recorded sale dates, prices and volumes by month. To reduce changes in property mix, the seasonality analysis compares months within balanced district/property-type/year cells.',
 'Measured pattern: adjusted monthly price deviations range from -2.58% to +2.12%. Removing an additional pooled linear month trend narrows this to -0.63% to +1.13%. These are descriptive patterns, not evidence that the calendar itself causes price changes.',
 'Trend inputs: sale year and elapsed years since 2011 represent long-term changes. Prices remain in nominal GBP rather than being deflated by a price index.',
 'Cyclical inputs: sine and cosine of sale month represent the annual cycle. December and January are close together on this circle, unlike treating their month numbers as far apart on a straight line.',
 'Evaluation: later-period MAE rises from £54,646 in validation to £70,492 in the temporal test. This reveals weaker transfer over time, but does not isolate inflation from changes in the types or locations of properties sold.')
sub('Leakage controls')
table(['Feature group','Treatment'],[['Target-derived fields','Sale price is the label only. Price per area is excluded.'],['EPC measurements','Lodgement precedes sale. Inspection chronology must be valid. Certificates are at most ten years old.'],['Identifiers','Identity and matching fields support audits, not prediction.'],['Coordinates','Postcode-validity dates mask historically inconsistent locations.'],['Historical prices','Only earlier training sales contribute. A four-month cutoff provides at least 90 days after the represented month. References freeze after 2020.']],[120,390])
bullets(
 'Past-only history: district-level mean log-price and sale counts use training transactions through the month four months before the prediction month. For a January prediction, this allows history through September of the previous year, leaving at least 90 days after that month ends.',
 'Frozen references: validation and test prices never update these histories. References stop after 2020, and unseen districts intentionally have no local training-price history.',
 'Availability limits: the publication lag is an assumption, not a verified registration timestamp for every sale. Source EPC addresses are unavailable for independently repeating the publisher’s address matching.')
page();title('Feature representation')
bullets(
 'Engineered inputs: calendar trends and cycles, area per room, inspection age, postcode area/district, earlier local log-price and sale count, and distance to a training-derived district centre extend the property and EPC fields.',
 'One-hot encoding: a categorical field with a small number of levels becomes one binary column per trained category. A flat sets propertytype=f to 1 and the other property-type columns to 0. This avoids inventing an ordering or numeric distance between categories.',
 'Frequency encoding: high-cardinality fields such as postcode or street become the proportion of training rows carrying that category. This describes how common a value is without creating thousands of binary columns. It does not encode sale prices.',
 'Missing and unknown categories: missing categorical values use the trained empty-string category. A genuinely unseen value produces an all-zero one-hot vector or zero frequency. The website applies the same rules as training.',
 'Numeric imputation: missing numeric values receive the training median. A separate missingness indicator records whether each value was absent, allowing the model to distinguish an imputed value from a real measurement.',
 'Clipping and scaling: training-fitted 0.1st/99.9th-percentile bounds limit extreme predictor values. We subtract the training median and divide by the training standard deviation after clipping. Long-term year/time trends remain able to extrapolate. Target prices are not clipped.',
 'Choosing the imputer: an internal chronological Ridge check gives MAE £86,322 for median imputation and £86,478 for property-type medians. Omitting missingness flags gives £86,619. We therefore retain median imputation with indicators.',
 'Reusable representation: 94 inputs become 292 encoded columns. Category maps, frequencies, medians, bounds, scales and column order are saved and reused unchanged for validation, test and website inference. Historical-availability checks record zero violations.')
page();title('Model benchmarking')
bullets(
 'Comparison: median, historical neighbourhood median, OLS and Ridge establish reference performance. Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, LightGBM and CatBoost test nonlinear alternatives.',
 'Fair tuning: all families use common 50,000-row training and 20,000-row validation samples for tuning. Selected settings then fit the full training cohort.',
 'PCA: scaling and principal components are learned from training data only. The 120 retained components explain 95.09% of scaled training variance. We compare each applicable model with and without this transformation.')
lookup={(r['name'],r['representation'],r['target']):r for r in benchmark}
models=['median','neighbourhood','ols','ridge','tree','forest','adaboost','gradient_boosting','xgboost','lightgbm','catboost']
rows=[]
for m in models:
 rows.append([model_names[m]]+[gbp(lookup[(m,rep,t)]['mae_gbp']) if (m,rep,t) in lookup else 'N/A' for rep,t in [('original','raw'),('original','log'),('pca','raw'),('pca','log')]])
table(['Model','Original / raw','Original / log','PCA / raw','PCA / log'],rows,[130,95,95,95,95])
text('Table 1. Validation MAE in GBP. Median baselines and simple OLS retain their original definitions and do not receive PCA variants.','SmallReport')
page();title('Targets and model selection')
sub('Returning log-price predictions to pounds')
bullets(
 'Log target: a log-price model learns z = ln(price) rather than the price itself. Taking logarithms compresses the expensive tail and changes which errors the model prioritizes.',
 'Back-transformation: if the model predicts z, we report exp(z) in GBP. For example, exp(ln(200000)) returns a price of £200,000. This is the inverse of the natural logarithm, not a currency conversion.',
 'Why a correction can matter: averaging on the log scale and then exponentiating generally does not equal averaging prices in pounds. For a squared-log-error model, the result represents an estimated conditional geometric mean rather than automatically estimating the arithmetic mean price.',
 'No smearing correction: smearing would multiply exp(z) by a factor estimated from exponentiated log residuals to address this retransformation bias. We apply no such factor. We assess the uncorrected predictions directly using the same GBP-scale metrics as raw-price models.',
 'Interpretation: this choice can contribute to different bias and error patterns between raw- and log-target variants. The selected winner predicts raw GBP directly, so its output does not require exponentiation.')
sub('Selected model')
text('Raw-price XGBoost uses 400 trees, depth 8, learning rate 0.05, row/column sampling fractions 0.8 and L2 regularization 5. Validation MAE is £54,646, RMSE £143,356 and R² 0.821. Log LightGBM follows at £55,329 MAE. Selection is fixed before final evaluation.')
text('PCA increases validation MAE in all 16 matched model/target comparisons. Settings are tuned separately, so this describes the selected pipelines rather than an isolated fixed-setting PCA effect. Log targets help several families, especially Ridge; raw prices perform best for the selected XGBoost configuration.')
page();title('Feature analysis and interpretability')
sub('A. Feature analysis and ablation')
bullets(
 'Question: ablation asks how well a model can learn when a particular source of information is unavailable. We remove one complete feature group, including its encoded columns and missingness indicators, rather than merely setting its values to zero.',
 'Reference fit: for each family, we first fit a model using all groups on the same 50,000 training rows and score it on the same 20,000 validation rows.',
 'Removal and refit: we remove location, property, EPC, history or time features in turn and train a new model from scratch. The remaining inputs, sampled rows and tuned hyperparameters stay fixed. We do not retune each reduced model.',
 'Score: the ablation effect is reduced-model MAE minus full-model MAE. A positive value means that removing the group worsens prediction. A negative value means the reduced model performs better in this diagnostic.',
 'Experiment count: eight model families each have one full-feature fit and five removal fits, giving 48 fits in total.',
 'Observed losses: removing property features increases XGBoost MAE by £10,431. Removing location increases it by £7,207, and removing history by £5,045. Ridge loses £21,580 when history is removed. Removing EPC-only fields improves Decision Tree MAE by £655.',
 'Limits: correlated groups may substitute for each other. Small changes can reflect sampling or fitting variation. The result measures predictive usefulness under this fixed design, not the causal effect of a property characteristic.')
sub('Feature selection and training-window checks')
bullets(
 'Correlation filtering: a training-only source-block filter worsens MAE by £2,035 for Ridge, £658 for Random Forest and £1,157 for XGBoost.',
 'Recent-window fits: equal-sized recent training windows improve Random Forest MAE by £2,418 and XGBoost by £307, but worsen Ridge by £642. Existing preprocessing and price-history references stay fixed, so this checks estimator sensitivity rather than rebuilding the entire pipeline.')
page();title('Interpretability and TreeSHAP')
sub('F. Comparing explanations across models')
bullets(
 'Permutation importance: we shuffle a feature group across validation records while keeping the model fixed. The change in MAE measures how much the fitted model relies on that group. Unlike ablation, this method does not retrain the model.',
 'Common design: 16 saved original/PCA pipelines use the same 300 validation records, three permutation seeds and two partial-dependence variables. For PCA pipelines, we perturb original inputs before applying the saved projection.',
 'Observed reliance: original-feature tree ensembles generally rely most on property characteristics. Ridge and AdaBoost rely most on local price history. Correlated inputs can share or substitute for predictive information.')
sub('How TreeSHAP explains the winner')
bullets(
 'Purpose: TreeSHAP computes SHAP feature contributions efficiently for tree ensembles. It explains how the model’s inputs move an individual prediction away from a baseline model output.',
 'Shapley principle: each contribution averages a feature’s marginal effect across different combinations of available features under the explainer’s reference assumptions. This allocates the prediction across inputs instead of relying on a single ordering.',
 'Additive explanation: baseline + sum of feature contributions = the model prediction. For our raw-price XGBoost model, these quantities are in GBP. We verify this sum against the saved predictions.',
 'Direction: a positive contribution pushes that prediction above the baseline. A negative contribution pushes it below. Neither sign proves that changing the feature would cause the property’s market value to change.',
 'Global ranking: we average the absolute contribution of each feature over 1,000 validation records. Prior local log-price ranks highest at approximately £75,436, followed by floor area at £64,213. Absolute values measure magnitude and do not indicate whether a feature always increases price.',
 'Limits: the allocation depends on the fitted model and the explanation assumptions. Correlated features can divide importance between themselves. TreeSHAP describes the model’s learned associations, not independent causal effects.')
page();title('Cross-model feature reliance')
picture('reports/phase7/feature_analysis.png',510,400)
text('Figure 3. Validation-MAE changes in £ thousands. A: group removal across eight families. F: grouped permutation across original-feature pipelines. The panels use separate scales.','SmallReport')
bullets('Reading the colours: a positive change means higher MAE after removal or permutation. Each panel has its own scale.', 'Different questions: ablation measures learning without a group after refitting. Permutation measures reliance on the group in a fixed fitted model.', 'Supporting results: the full original/PCA permutation comparison covers 16 pipelines in reports/phase6/cross_model_explanations.md.')
page();title('Feature groups and saved explanations')
text('Feature groups follow the Phase 6 code. Ablation removes all encoded columns in a group and refits with fixed tuned hyperparameters on common samples. Permutation changes a group in a fitted model without refitting. Neither procedure isolates causal effects.')
table(['Group','Definition'],[
 ['Location','Postcode, street, locality, town/city, district, county, latitude and longitude fields, including encoded categories.'],
 ['Property','Floor area, habitable/heated rooms, EPC property type, built form, construction age, and remaining non-location/non-time/non-history property fields.'],
 ['EPC','Other epc_-prefixed fields: energy ratings, efficiency, costs and certificate characteristics.'],
 ['History','prior_-prefixed fields: past local price level and transaction count.'],
 ['Time','sale_, time_ and month_-prefixed fields: sale period, trend and cyclical month encodings.']],[80,430])
text('The 48 ablations hold samples and hyperparameters fixed. The 16 original/PCA pipelines retain their fitted transformations during grouped permutation. Original-versus-PCA benchmarks use separately tuned settings. Feature-selection and recent-window studies retain the original preprocessing/history, limiting causal attribution to any one transformation.')
sub('Winner: mean absolute TreeSHAP')
picture('reports/phase6/winner_shap.png',510,280)
text('Figure 4. Ten largest mean absolute TreeSHAP contributions over 1,000 validation records, in GBP. Importance measures average magnitude, not the direction of an individual effect. The values come from the saved winner analysis.','SmallReport')
page();title('Floor-area partial dependence')
picture('reports/phase6/floor_area_pdp.png',510,290)
text('Figure 5. Saved raw-price XGBoost partial dependence for floor area, averaged over 1,000 validation records. The ten grid points span the 5th to 95th percentiles of a 10,000-row training sample.','SmallReport')
pdp_rows=read_rows('floor_area_pdp.csv')
text(f"The encoded grid converts to square metres using area = encoded value × {evidence['pdp_decoding']['scale']:.8f} + {evidence['pdp_decoding']['median']:g}. Preprocessing clips area to its training bounds before scaling. The displayed grid lies inside those bounds.")
text(f"Mean predicted price rises at every saved grid point, from {gbp(pdp_rows[0]['mean_prediction_gbp'])} at {float(pdp_rows[0]['floor_area_m2']):.1f} m² to {gbp(pdp_rows[-1]['mean_prediction_gbp'])} at {float(pdp_rows[-1]['floor_area_m2']):.1f} m². The curve shows no sustained plateau over this range. Ten points do not establish smooth behaviour between them or beyond the sampled range.")
text('The procedure replaces the encoded area value while leaving other features, including rooms and the area-missing indicator, unchanged. Some resulting combinations may be implausible. The curve describes model associations and does not estimate the causal effect of enlarging a property.')
page();title('Model efficiency')
text('The analysis compares fit time, batch prediction latency, saved model size and accuracy on common final splits. Measurements describe a single execution environment rather than repeated hardware-controlled benchmarks.')
text('The table selects the lowest-validation-MAE original-feature variant per family. The full 36-variant timing, size and accuracy results remain in reports/phase5/benchmark.csv. Timings are single-run batched wall-clock measurements using time.monotonic with two configured threads. Original CPU and RAM hardware specifications are not recorded. Fit time includes feature preparation/projection within the timed stage. Prediction time includes batched projection and inference. These are not browser latency measurements.')
rows=[]
for m in models:
 r=min((r for r in benchmark if r['name']==m and r['representation']=='original'),key=lambda r:float(r['mae_gbp']))
 rows.append([model_names[m]+' / '+r['target'],gbp(r['mae_gbp']),f"{float(r['training_seconds']):,.2f}",f"{float(r['milliseconds_per_prediction'])*1000:.2f}",(f"{float(r['model_bytes'])/1024**2:.2f} MiB" if float(r['model_bytes'])>=1024**2 else f"{float(r['model_bytes'])/1024:.1f} KiB" if float(r['model_bytes'])>=1024 else f"{int(r['model_bytes'])} B")])
table(['Model / target','MAE','Fit (s)','Batch µs/row','Saved size'],rows,[150,90,90,90,90])
picture('reports/phase7/efficiency.png',510,240)
text('Figure 6. Validation MAE versus fit time for original/PCA feature-model variants. The horizontal axis is logarithmic. Shared PCA fitting is excluded.','SmallReport')

page();title('Original versus PCA efficiency')
text('Raw XGBoost fits in 74 seconds and occupies 1.95 MiB. The raw Forest requires about 27 minutes and 236 MiB with higher MAE. Log LightGBM fits in 42 seconds with similar MAE. Shared PCA fitting takes 15.47 seconds. Saved PCA pipelines include the projection. Median-baseline file sizes exclude external reference data. Batch throughput does not directly measure interactive-request latency.')
orig=lookup[('xgboost','original','raw')];pca=lookup[('xgboost','pca','raw')]
table(['Raw XGBoost','Fit (s)','Batch µs/row','Saved MiB','Validation MAE'],[[label,f"{float(r['training_seconds']):.2f}",f"{float(r['milliseconds_per_prediction'])*1000:.2f}",f"{float(r['model_bytes'])/1024**2:.2f}",gbp(r['mae_gbp'])] for label,r in [('Original',orig),('PCA',pca)]],[130,85,100,85,110])
text(f"Shared PCA fitting takes {float(pca['shared_pca_fit_seconds']):.2f} seconds in addition to per-model fit time. The saved PCA bundle includes its scaler and projection. Hyperparameters differ across these selected pipelines, so this comparison describes complete configurations rather than the isolated effect of dimensionality reduction.")
text('The complete CSV reports each of the 36 variants, including variants omitted from the main per-family efficiency table. File sizes describe serialized model bundles. Baseline reference data may reside externally. Single-run timings do not establish statistical uncertainty or performance on another machine.')
page();title('Evaluation across validation and holdouts')
selected=evaluation['train/original/xgboost-raw-0']
validation=lookup[('xgboost','original','raw')]
metric_rows=[('Validation',validation),('Temporal',selected['test']),('Unseen districts',selected['geographic'])]
table(['Split','Sales','MAE','RMSE','R²','Median APE','Log RMSE'],[[label,f"{int(r['rows']):,}",gbp(r['mae_gbp']),gbp(r['rmse_gbp']),f"{float(r['r2']):.3f}",f"{float(r['median_ape_percent']):.2f}%",f"{float(r['log_rmse']):.3f}"] for label,r in metric_rows],[82,58,75,80,45,85,85])
text(f"Mean signed error is prediction minus observed price: {gbp(selected['test']['bias_gbp'])} on the temporal holdout and {gbp(selected['geographic']['bias_gbp'])} on unseen districts. Median APE is the median absolute percentage error. Log RMSE is the square root of mean squared natural-log error. It is undefined (N/A) when a model predicts any nonpositive price.")
sub('Descriptive holdout comparison')
comparison=[('Frozen raw XGBoost','xgboost-raw-0'),('Log LightGBM','lightgbm-log-0'),('Raw Random Forest','forest-raw-0'),('Historical neighbourhood','neighbourhood-raw-0')]
table(['Model','Temporal MAE','Temporal RMSE','Unseen MAE','Unseen RMSE'],[[label,*[gbp(evaluation['train/original/'+job][split][metric]) for split in ('test','geographic') for metric in ('mae_gbp','rmse_gbp')]] for label,job in comparison],[150,90,90,90,90])
text('These scores describe transfer after validation-based selection. They do not choose a new winner. Full metrics for all variants remain in reports/phase6/heldout_metrics.csv.')
sub('Previously seen versus unseen properties')
table(['Temporal test properties','Sales','Distinct groups','MAE'],[[r['property_status'],f"{int(r['sales']):,}",f"{int(r['property_groups']):,}",gbp(r['mae_gbp'])] for r in read_rows('seen_property_errors.csv')],[210,90,110,100])
text('Previously seen means that the property group occurs in training, not that its future sale price is available. Joining saved test predictions to original property-group IDs confirms 33,880 shared groups and 120,814 evaluated sales. This is a descriptive error slice, not a refit or an independent causal comparison.')
text('The validation-selected model remains fixed across both holdouts. Temporal MAE is approximately 29% above validation MAE. Unseen-district MAE is another 45% above temporal MAE. Negative signed errors indicate underprediction. Location shift and absent local history occur together, so this comparison does not isolate their individual effects.')
page();title('Price-tail errors and interval coverage')
sub('Price-percentile errors')
table(['Holdout','Group','Price cutoff','Sales','MAE'],[[('Temporal' if r['holdout']=='test' else 'Unseen districts'),r['price_group'],('≤ ' if r['price_group']=='Bottom 5%' else '≥ ')+gbp(r['cutoff_gbp']),f"{int(r['sales']):,}",gbp(r['mae_gbp'])] for r in percentiles],[105,85,115,65,140])
text('Cutoffs use actual prices independently within each 2022–2023 holdout and NumPy linear 5th/95th quantiles. Inclusive thresholds retain all ties, so group sizes can exceed exactly 5%. These are descriptive evaluation slices. Cutoffs do not enter model fitting or selection. They differ from the earlier training-defined 10th/90th-percentile bands. All four rows are independently recomputed from the original saved per-sale predictions and agree with price_percentile_errors.csv. Those row-level files remain outside the compact submission.','SmallReport')
sub('Prediction intervals')
text('A nominal 90% split-conformal interval uses absolute residuals from 70,731 temporal sales in 2022. The radius is £136,468 and lower bounds are clipped at zero. Separate 2023 data measures interval coverage. The year 2022 therefore serves as calibration, not independent interval-test data.')
table(['2023 holdout','Overall coverage','High-price coverage'],[['Temporal','88.54%','56.81%'],['Unseen districts','79.36%','28.88%']],[170,170,170])
text('High-price interval groups use training-defined upper-decile cutoffs, distinct from the 5% MAE table. Time and geographic shift weaken exchangeability. The fixed radius is not property-specific and does not guarantee 90% coverage. Residual flags describe unusual model errors rather than establish under- or overvaluation.')
text('Randomly masking 10%/30% of observed numeric EPC values increases XGBoost validation MAE by £4,059/£13,152 across three seeds. Real missingness can be structured by property type, price and year, so this MCAR stress test does not cover every mechanism.')
page();title('Unusual-sale residual examples')
text('A sale is flagged below the model interval when its observed price is below max(0, prediction − radius), or above when it exceeds prediction + radius. The radius is calibrated on 2022 temporal sales. The following counts and anonymous examples use 2023 only.')
table(['Holdout','Above range','Below range','Within range'],[[label,*[f"{int(next(r['sales'] for r in read_rows('unusual_sale_counts.csv') if r['holdout']==split and r['flag']==flag)):,}" for flag in ('above_model_interval','below_model_interval','within_interval')]] for label,split in [('Temporal','test'),('Unseen districts','geographic')]],[150,120,120,120])
table(['Holdout / flag','Observed','Predicted','Signed residual','Lower','Upper'],[[('Temporal' if r['holdout']=='test' else 'Unseen districts')+' / '+('above' if r['flag'].startswith('above') else 'below'),*[gbp(r[k]) for k in ('observed_gbp','predicted_gbp','signed_residual_gbp','lower_gbp','upper_gbp')]] for r in read_rows('unusual_sale_examples.csv')],[105,81,81,81,81,81])
text('Signed residual is prediction minus observed price. Above/below refers to the observed sale relative to the model interval, not the sign of the residual. Examples select the first transaction ID in each flag/holdout group for deterministic reproduction. No addresses, postcodes or identifiers are displayed. They are illustrative, not representative estimates of the error distribution.')
text('Counts and examples come directly from the saved interval arrays, rather than being inferred from overall coverage. These flags identify unusual model residuals. A claim of market mispricing requires independent evidence about property condition, transaction circumstances and contemporaneous market value.')
page();title('Website inference demonstration')
picture('reports/phase7/website_corrected.jpg',510,590)
text('Figure 7. Browser capture of the corrected packaged application: raw XGBoost estimate, calibrated range and nearby model estimates. Teal marks the chosen property, soft red marks postcode-prefix matches, and blue marks other flats. Displayed prices are predictions, not recorded sales.','SmallReport')
text('A fresh Python 3.12 environment passes all 18 automated tests. Browser checks cover postcode validation, filtered search, property selection, model switching, estimate display, the calibrated range, model comparison and map rendering. Property/model changes delete the stored estimate. Switching away and back requires a fresh Show estimate request. Ordinary reruns retain the result for the unchanged selection.')
page();title('Functional website and reproduction')
text('The Streamlit interface searches recorded 2022–2023 holdout properties by location, property type, postcode, floor-area range and habitable-room count. Selectable cards preserve access to every matching property. The chosen model produces the property estimate and nearby model estimates for up to 1,000 distinct held-out flats at their recorded sale dates. The selected property can be another property type.')
text('The map uses representative postcode coordinates: teal marks the selection, soft red marks postcode-prefix matches and blue marks other flats. Recorded sale prices are absent from the interface. Optional comparison shows the top three validation-ranked variants. The calibrated range appears only for raw-price XGBoost.')
text('The standalone website contains its own data, models, preprocessing and configuration. Its backend performs inference without training-pipeline imports. Tests verify encoded inputs, model predictions, filters, selection/model changes, map payload and isolated execution. A deterministic 400-record parity check compares DuckDB-to-Pandas inputs against the original training transform: one vector matches before missing-category normalization and all 400 match afterward. Frozen XGBoost predictions also match, and the original model hash remains intact. Tests cover the 1,000-flat map batch path. The UI explains the fixed interval margin and measured 2023 coverage.')
sub('Launch instructions')
text('Use Python 3.12. From website_files/:','SmallReport')
for command in ['python3.12 -m venv .venv','.venv/bin/python -m pip install -r requirements.txt','.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501']:text(command,'SmallReport')
text('Open http://localhost:8501. The bundle contains 126,909 historical holdout rows and nine fitted models. Of these rows, 99,973 meet the broadest selectable limits of 10–1,000 m² and 1–30 habitable rooms. Search excludes missing measurements and measurements outside those bounds. Raw CSV bundles, processing caches and duplicated experiment assets are unnecessary for inference. The full project retains the pipeline for reproduction. The sharing copy contains its source code for study.')
sub('Conclusion')
text('Property characteristics and prior local prices improve substantially over simple baselines. Later-period, unseen-district and high-price errors demonstrate the limits of historical generalization. The project combines reproducible leakage controls, systematic model comparisons, analyses A/C/F and a functional model-integrated interface.')
page();title('Sources and attribution')
for s in ['[1] Chi, B., Dennett, A., Oléron-Evans, T., and Morphet, R. House Price Per Square Metre in England and Wales, 1995–2024. UK Data Service, study 857911. DOI: 10.5255/UKDA-SN-857911.', '[2] Chi et al. A new attribute-linked residential property price dataset for England and Wales, 2011–2019. UCL Open: Environment.', '[3] HM Land Registry Price Paid Data and reuse terms. Third-party address rights have separate conditions.', '[4] Office for National Statistics postcode product licences and National Statistics Postcode Lookup attribution.', 'Contains HM Land Registry data © Crown copyright and database right 2021, licensed under the Open Government Licence v3.0. Source: Office for National Statistics licensed under the Open Government Licence v3.0. Postcode data includes OS and Royal Mail copyright/database rights. The package retains the source notices.']:text(s,'SmallReport')
def footer(canvas,doc):
 canvas.setFont('ReportSans',9);canvas.setFillColor(colors.black);canvas.drawRightString(553,28,str(doc.page))
doc=SimpleDocTemplate(str(OUT),pagesize=(595.28,841.89),rightMargin=42,leftMargin=42,topMargin=36,bottomMargin=52,title='Predicting Real Estate Prices',author='Vansh Desai; Parth Kapoor; Atharva Jakhi; Shaurya Singh; Dev Taggar')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
(ROOT/'reports/Submission_Report.md').write_text('\n'.join(source))
from pypdf import PdfReader, PdfWriter
writer=PdfWriter();reader=PdfReader(str(OUT))
for pdf_page in reader.pages:writer.add_page(pdf_page)
writer.add_metadata({'/Title':'Predicting Real Estate Prices','/Author':'Vansh Desai; Parth Kapoor; Atharva Jakhi; Shaurya Singh; Dev Taggar'})
with OUT.open('wb') as stream:writer.write(stream)
print(OUT)
