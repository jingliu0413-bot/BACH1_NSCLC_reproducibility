# Copy v1 source tables and v1 pipeline outputs that the additional analyses read from in/.
import shutil, os
from _paths import R, O
S=R+'/source_data/manuscript_submission_20260911/'
for f in ['external_bach1_signature_targets.csv','phenotype_pathway_signature_targets.csv','dorothea_all_tf_hypoxia_contextual_benchmark.csv',
          'scrna_cohort_split_dorothea_hypoxia_correlations.csv','tcga_bach1_hypoxia_adjusted_models.csv','tcga_luad_lusc_bach1_hypoxia_patient_scores.csv']:
    shutil.copy(S+f,O)
shutil.copy(R+'/resources/bach1_external_signatures/dorothea_human_ABC_decoupler.csv',O)
shutil.copy(R+'/out/external_bach1_activity_primary/tables/external_bach1_activity_scores_by_cell.csv.gz',O)  # from scripts/run_external_bach1_activity_analysis.py
print('staged to',O)
