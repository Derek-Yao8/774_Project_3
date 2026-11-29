import html, json, os
from pathlib import Path
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1]/"tmp/matplotlib"))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak


def plot_embedding(z,clusters,splits,path):
    # Visualization only: no predictions or model choices use this PCA.
    pca=PCA(n_components=2).fit(z[splits=='train']);coords=pca.transform(z)
    fig,ax=plt.subplots(figsize=(7,4))
    scatter=ax.scatter(coords[:,0],coords[:,1],c=clusters,cmap='tab10',s=8,alpha=.65)
    ax.set(xlabel='PC1 (fitted on training embeddings)',ylabel='PC2',title='Joint representation: exploratory clusters, all splits')
    fig.colorbar(scatter,ax=ax,label='Cluster index');fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)


def write_pdf(path,title,sections):
    styles=getSampleStyleSheet();styles['BodyText'].fontSize=9;styles['BodyText'].leading=12
    styles['Title'].textColor=colors.HexColor('#17364b')
    styles['Heading2'].keepWithNext=True
    story=[Paragraph(html.escape(title),styles['Title']),Spacer(1,10)]
    for heading,text in sections:
        if heading=='PAGEBREAK': story.append(PageBreak());continue
        story.append(Paragraph(html.escape(heading),styles['Heading2']))
        if isinstance(text,Path): story.append(Image(str(text),width=6.3*inch,height=3.6*inch))
        else:
            for para in str(text).split('\n\n'):
                story.append(Paragraph(html.escape(para),styles['BodyText']));story.append(Spacer(1,6))
    def footer(canvas,doc):
        canvas.setFont('Helvetica',8);canvas.setFillColor(colors.grey)
        canvas.drawString(45,27,'Project 3 | Biomedical multimodal representation agent | CPU experiments')
        canvas.drawRightString(565,27,str(doc.page))
    SimpleDocTemplate(str(path),pagesize=(612,792),rightMargin=45,leftMargin=45,topMargin=38,bottomMargin=42).build(story,onFirstPage=footer,onLaterPages=footer)


def metric_text(r):
    ret=r['retrieval'];cp=r['downstream']['cross_modal_prediction'];cl=r['downstream']['clustering']
    return (f"Selected: {r['selected_method']}. Samples: {r['samples']}. "
            f"Validation selection score: {r['validation_selection_score']:.4f} ({r['selection_metric']}).\n\n"
            f"Held-out paired retrieval: mean R@1 {ret['mean_recall_at_1']:.4f}; random-ranking expectation {ret['chance_recall_at_1']:.4f}; "
            f"gallery {ret['gallery_size']}. A-to-B R@5 {ret['a_to_b']['recall_at_5']:.4f}, B-to-A R@5 {ret['b_to_a']['recall_at_5']:.4f}.\n\n"
            f"Cross-modal prediction: mean normalized MSE {cp['mean_normalized_mse']:.4f} "
            '(below 1 beats a training-mean predictor; targets are train-fitted, standardized SVD features). '
            f"Clustering: k={cl['k']}, test silhouette={format(cl['test_silhouette'], '.4f') if cl['test_silhouette'] is not None else 'undefined'}. "
            f"Untrained encoder R@1 {r['controls']['untrained_encoder_retrieval']['mean_recall_at_1']:.4f}; "
            f"shuffled-pair R@1 {r['controls']['shuffled_pair_retrieval']['mean_recall_at_1']:.4f}.")


def interpretation(r):
    ret=r['retrieval']; score=ret['mean_recall_at_1'];base=r['controls']['untrained_encoder_retrieval']['mean_recall_at_1']
    text=('The selected encoder improves paired retrieval over the untrained control on this split. ' if score>base else
          'The selected encoder does not improve paired retrieval over the untrained control on this split. ')
    text+='No statistical significance is claimed from a single small test set. '
    nmse=r['downstream']['cross_modal_prediction']['mean_normalized_mse']
    text+=('Cross-modal prediction improves on the training-mean baseline in reduced feature space. ' if nmse<1 else
           'Cross-modal prediction does not improve on the training-mean baseline on average. ')
    return text+'Embedding separation and silhouette alone cannot establish biological validity.'


def generate_report(out,cfg,plan,r,candidates,preprocessing):
    if plan.get('schema_version')=='2.0':
        selected=r['selected_configuration']
        review=r.get('validation_review')
        if review:
            plan=dict(plan, reason=plan['reason']+'\n\nValidation decision ('+review['action']+'): '+review['reason'])
        encoders=', '.join(f"{e['name']} {e['architecture']} encoder" for e in selected['encoders'])
        training=selected['training']
        description=(f"The selected workflow used {encoders} and {selected['fusion']['method']} fusion "
                     f"with {selected['latent_dim']} dimensions per view. "
                     f"It trained with {selected['method']}, a batch size of {training['batch_size']}, "
                     f"and learning rate {training['learning_rate']}. "+selected['reason'])
        plan=dict(plan,encoder=description,foundation_models='Encoders were trained from scratch on the local CPU.')
        preprocessing=[{'modality':p['specification']['name'],
                        'steps':f"{p['specification']['method']}, producing {p['output_dim']} features. "
                                +p['specification']['reason']} for p in preprocessing]
    narrative = interpretation(r)
    interpretation_path = out/'interpretation'/'interpretation.json'
    if interpretation_path.exists():
        record = json.loads(interpretation_path.read_text())
        if record['status'] == 'completed':
            narrative = '\n\n'.join(item['text'] for item in record['findings'])
            narrative += '\n\nAI-generated interpretation of frozen results; no model selection or training changes were made.'
        else:
            narrative += '\n\nAI interpretation unavailable; this is a rule-based summary. See interpretation/status.json.'
    sections=[('Objective and data',cfg['objective']+'\n\nSource: '+cfg.get('source','user-supplied')),
       ('Agent decisions',plan['reason']+'\n\n'+plan['encoder']+'\n\n'+plan['foundation_models']),
       ('Preprocessing','\n\n'.join(p['modality']+': '+p['steps'] for p in preprocessing)),
       ('Validation experiments','\n\n'.join(f"{c.get('candidate_id',c['method'])} ({c['method']}): "+(f"best validation score {c['best_validation_score']:.4f}, epoch {c['best_epoch']}" if c['status']=='success' else c['error']) for c in candidates)),
       ('Held-out quantitative and downstream findings',metric_text(r)),('Interpretation',narrative),
       ('PAGEBREAK',''),('Limitations','\n\n'.join(r['limitations'])),('Joint embedding',out/'embedding.png'),
       ('Reproducibility','The source hashes, dependency versions, immutable split IDs, candidate histories, preprocessing objects, model checkpoint, and per-sample embeddings are saved beside this report. Only load trusted pickle/checkpoint files.')]
    if plan.get('schema_version')=='2.0':
        sections=[item for item in sections if item[0]!='PAGEBREAK']
    md='# '+cfg['name']+'\n\n'+'\n\n'.join('## '+h+'\n\n'+(f'![Embedding]({t.name})' if isinstance(t,Path) else t) for h,t in sections if h!='PAGEBREAK')
    (out/'generated_report.md').write_text(md)
    write_pdf(out/'generated_report.pdf',cfg['name'],sections)
    (out/'generated_report.html').write_text('<!doctype html><meta charset="utf-8"><title>Agent findings</title><style>body{font:16px system-ui;max-width:900px;margin:40px auto;line-height:1.6}img{max-width:100%}pre{white-space:pre-wrap}</style>'+''.join('<h2>'+html.escape(h)+'</h2>'+('<img src="embedding.png">' if isinstance(t,Path) else '<p>'+html.escape(t).replace('\n\n','</p><p>')+'</p>') for h,t in sections if h!='PAGEBREAK'))


def submission_report(root, run_paths=None, report_path=None):
    root=Path(root);runs=[Path(p) for p in run_paths] if run_paths else [root/'outputs/dataset_1',root/'outputs/dataset_2']
    rs=[json.loads((p/'results.json').read_text()) for p in runs]
    if any(r.get('schema_version')=='2.0' for r in rs):
        return planned_submission_report(root,runs,rs,report_path)
    policy_only=all(r.get('planner_backend','policy')=='policy' for r in rs)
    planner_description=(
        'The recorded experiments used the deterministic policy backend. An optional, independently validated Codex planner is available in the current source but was not used for these measurements. '
        if policy_only else
        'These recorded runs used the following planning backends: '+', '.join(sorted({r.get('planner_backend','policy') for r in rs}))+'. Backend identity is retained in each results file. ')
    planner_limit=(
        'The reported experiments used a bounded policy candidate set. The optional Codex adapter has mock contract tests; no live Codex result is claimed here. '
        if policy_only else
        'The planner chooses only among implemented CPU methods and is subject to independent schema and budget validation. No unrestricted model synthesis or live-planner reliability comparison is established. ')
    sections=[('System overview',
      'A local agent accepts a paired dataset manifest and a user objective. '+planner_description+'Its tools ingest and profile data, propose suitable objectives, fit modality-specific preprocessing, train candidate encoders, compare validation evidence, evaluate a selected checkpoint on held-out data, run downstream analyses, and generate an auditable report. The default policy workflow requires no API keys or paid model service. Both planning backends are constrained to implemented CPU tools. Current package, stage scripts, failure records, and submission layout follow Projects 1 and 2; the original experiment source is retained separately.'),
      ('Architecture and decision loop',
       'Manifest + objective -> schema and pairing checks -> group-aware 60/20/20 split -> training-only profile -> candidate plan -> training and early stopping -> validation selection -> held-out evaluation -> report. Actual group sizes can change split proportions. All learned transformations fit only on training rows. Exact repeated captions and resized image content are grouped; user metadata can supply patient/study groups. Missing modalities and inconsistent IDs fail explicitly.\n\n'
       'An image/text or retrieval objective proposes symmetric paired InfoNCE and InfoNCE plus reconstruction. Other paired quantitative views propose aligned autoencoding and InfoNCE plus reconstruction. Classification requests with supplied labels propose cross-entropy plus paired contrastive learning and an unsupervised alternative. The objective, data kinds, label availability, and bounded compute budget determine the workflow. Each candidate is trained; validation feedback selects both checkpoint and final method. This is a policy search over implemented tools, not unrestricted method synthesis.'),
      ('Tools, encoders, and training objectives',
       'Python, PyTorch, NumPy/SciPy, scikit-learn, Pillow, h5py, Matplotlib, and ReportLab implement the system. Independent two-layer MLPs (128 hidden units, 24 output dimensions) project training-fitted modality features to unit-normalized embeddings. Symmetric InfoNCE uses matched pairs as positives and batch negatives (temperature 0.15). Reconstruction uses feature-space MSE; aligned autoencoding adds cross-view MSE with weight 5. Contrastive/reconstruction mixes InfoNCE and 0.5 MSE. A supervised candidate adds cross-entropy when labels are supplied.\n\n'
       'AdamW uses learning rate 0.002, weight decay 0.001, batches up to 128, a per-candidate epoch ceiling recorded in each plan, patience 7, fixed seed 42, and two CPU threads. No pretrained foundation model is used; the CPU budget favors small models. Averaged normalized view embeddings form the joint representation. Decoders reconstruct standardized reduced features, not original images or counts.'),
      ('PAGEBREAK',''),('Data and preprocessing',
       'Dataset 1: 600 genuine ROCOv2 image-caption pairs, first source-training rows from the public eltorio/ROCOv2-radiology mirror, revision 80ffeef4eb8d34d27cb5c2815305f1d8aee8a83c. The experiment uses its own internal split, not the official benchmark split. Images use grayscale 32x32 pixels; captions use training-vocabulary unigram/bigram TF-IDF (maximum 2000 features).\n\n'
       'Dataset 2: 1800 seeded cells sampled from the public 10x PBMC granulocyte-sorted 10k paired RNA/ATAC matrix (Cell Ranger ARC 1.0.0). Both modalities are measured in the same cells. Training-variance selection retains up to 2000 genes/peaks. RNA uses library normalization to 10,000 and log1p; ATAC uses library-normalized TF-IDF with training IDF. Each modality uses training-fitted truncated SVD (up to 64 dimensions) and standardization. No cell-type labels are invented.'),
      ('Experimental results: ROCOv2',metric_text(rs[0])+'\n\n'+interpretation(rs[0])),
      ('Experimental results: PBMC Multiome',metric_text(rs[1])+'\n\n'+interpretation(rs[1])),
      ('PAGEBREAK',''),('Agent behavior and downstream analysis',
       '\n\n'.join(f"{r['dataset']}: selected {r['selected_method']} using {r['selection_metric']}." for r in rs)+'\n\n'
       'Retrieval is evaluated in both directions against the held-out paired gallery. An untrained neural encoder and a shuffled-pair control provide reference points. Ridge cross-modal predictors fit training embeddings to the opposite modality\'s reduced features and evaluate test error relative to a training-mean predictor. K-means selects k from 2, 3, 4, 5, 6, 8 by validation silhouette and predicts held-out assignments. Clusters are exploratory. No diagnostic interpretation or PBMC cell-type annotation is claimed.'),
      ('Strengths',
       'One command executes acquisition, two modality-aware experiments, model selection, evaluation, and deliverable generation. Decisions and candidate histories are saved; reproducibility records include source hashes, split identities, seed, package versions, preprocessing state, model checkpoints, and per-sample representations. The architecture separates ingestion, policy, learning, evaluation, and reporting. It rejects invalid pairings, nonfinite matrices, negative counts, insufficient independent groups, and unsupported tasks instead of silently fabricating results.'),
      ('Limitations and next steps',
       'These are small local CPU experiments with one seed and one split. '+planner_limit+'The image encoder lacks pretrained medical semantics; resizing removes detail. Negative transfer or chance-level retrieval is possible and is reported directly. Exact caption/image duplicates are grouped, but ROCO article and patient identifiers are absent, so related-study leakage cannot be excluded. PBMC data come from one donor, and reduced-feature prediction and cluster silhouette do not validate cell biology. Missing-view fusion, more than two views, unseen-site validation, uncertainty across seeds, and domain foundation-model fine-tuning remain future work. The implemented classification branch is covered by synthetic integration tests rather than a labeled biomedical experiment.'),
      ('Reproducibility and output guide',
       'Run: python scripts/setup_datasets.py, then python scripts/run_submission.py --out outputs/new_run (inside the project virtual environment). The compatibility script run_project.py combines these steps. Saved submission results are under submission/results/. The standalone interface is python -m multimodal_agent --manifest configs/roco.json --output outputs/custom_run --objective "retrieve paired radiology images and captions" --task retrieval. Each run saves representations.npz, transformed_features.npz, results.json, plan.json, experiments.json, preprocessing.json, splits.json, provenance.json, preprocessors.pkl, model.pt, and generated reports. Top-level generated_report_1.pdf and generated_report_2.pdf accompany this report.'),
      ('References',
       '[1] Ruckert et al. ROCOv2: Radiology Objects in COntext Version 2 (2024). https://arxiv.org/abs/2405.10004 ; source https://zenodo.org/records/8333645 ; mirror https://huggingface.co/datasets/eltorio/ROCOv2-radiology .\n\n'
       '[2] 10x Genomics. PBMC granulocyte-sorted 10k Multiome dataset, Cell Ranger ARC 1.0.0. Source matrix URL is stored in configs/pbmc.json and the generated provenance.\n\n'
       '[3] Radford et al. Learning Transferable Visual Models From Natural Language Supervision. ICML 2021. https://arxiv.org/abs/2103.00020 . Paired symmetric contrastive objective only; pretrained CLIP weights are not used.\n\n'
       '[4] Chen et al. A Simple Framework for Contrastive Learning of Visual Representations. ICML 2020. https://arxiv.org/abs/2002.05709 .')]
    write_pdf(Path(report_path) if report_path else root/'report.pdf','Project 3: An Agent for Multimodal Representation Learning',sections)


def planned_submission_report(root,runs,results,report_path=None):
    """Current-run summary derived from executed configurations, never fixed legacy claims."""
    sections=[('Implemented stage',
        'The workflow inspects paired training observations, requests a structured plan, independently validates its scientific and resource constraints, executes each candidate, chooses by validation evidence, and evaluates the winner on held-out observations. After initial training the planner reviews validation evidence and can propose one revised candidate.'),
        ('Architecture and decision authority',
         'The planner selects per-view preprocessing, linear/MLP/image-CNN encoders, hidden widths, mean/concatenated fusion, latent dimension, learning objective, and optimizer/loss/stopping settings. The executor records the exact configuration and the fitted feature dimensions. Invalid configurations cannot enter training. Image decoding to 32x32 grayscale is a fixed acquisition contract. All fitted transformations use training data only.'),
        ('Evaluation contract',
         'Retrieval uses validation mean bidirectional recall at one; classification uses validation balanced accuracy. Prediction and clustering objectives use validation cross-modal normalized MSE against fixed reference features shared by all candidates. Candidate reconstruction losses in differing feature spaces are never compared for selection. Reference and candidate preprocessing both fit on training observations. Test feature transformations occur after the winner is frozen. Downstream tools evaluate retrieval, Ridge cross-view prediction, and K-means with validation-selected k.'),
        ('Tools and provenance',
         'Python, PyTorch, SciPy, scikit-learn, Pillow, h5py, Matplotlib and ReportLab provide CPU execution. The Codex CLI adapter is reused from Project 2, with schema validation and logs. Actual planner backend identity is listed below. An injected test response is not evidence of a live model call. Plans, configurations, fitted preprocessors, checkpoints, histories, split IDs, source hashes and metrics are saved.')]
    for run,r in zip(runs,results):
        config=r.get('selected_configuration')
        details=f"Planner backend: {r.get('planner_backend','policy')}; execution: {r.get('planner_execution','historical policy')}. "
        if config:
            details+=f"Candidate: {config['id']}; fusion: {config['fusion']['method']}; per-view latent dimension: {config['latent_dim']}.\n\n"
            details+='Preprocessing: '+'; '.join(f"{p['name']}: {p['method']}, feature budget {p['features']}, SVD components {p['components']}, standardize={p['standardize']}, ngram={p['ngram']}" for p in config['preprocessing'])+'.\n\n'
            details+='Encoders: '+'; '.join(f"{e['name']}: {e['architecture']}, hidden width {e['hidden_dim']}" for e in config['encoders'])+'.\n\n'
            details+='Training configuration: '+json.dumps(config['training'],sort_keys=True)+'.'
        review=r.get('validation_review')
        if review:
            details+='\n\nValidation review ('+review['action']+'). '+review['reason']
        sections += [('PAGEBREAK',''),(r['dataset'],details),('Measured results',metric_text(r)),
                     ('Interpretation',interpretation(r)),('Limits of this run',' '.join(r['limitations']))]
    sections += [('Reproducibility and remaining work',
        'The generated reports and machine-readable artifacts are the source of measured findings. These experiments reuse the baseline split protocol. Independent cohorts would provide a stronger test of generalization. No biological or clinical validity is inferred from these small CPU experiments.')]
    target=Path(report_path) if report_path else Path(root)/'report.pdf'
    write_pdf(target,'Project 3: Configured Multimodal Learning Workflow',sections)
