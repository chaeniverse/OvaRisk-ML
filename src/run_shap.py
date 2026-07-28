import os, sys, json, pickle, argparse
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from catboost import CatBoostClassifier

# data_prep now lives in data/; run relative paths (Data_Manuscript/...) from project root
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, 'data'))
os.chdir(_ROOT)
from data_prep import load_iteration

def _build_LR(ho):
    solver = ['newton-cg', 'lbfgs', 'liblinear'][ho['solver']]
    return LogisticRegression(tol=1e-4, solver=solver,
                              max_iter=ho['max_iter'], random_state=42)

def _build_RF(ho):
    return RandomForestClassifier(max_depth=int(ho['max_depth']),
                                  min_samples_leaf=ho['min_samples_leaf'],
                                  n_estimators=100, random_state=42)

def _build_XGB(ho):
    return xgb.XGBClassifier(max_depth= int(ho['max_depth']),
                            learning_rate=ho['learning_rate'],
                            n_estimators=100,
                            gamma= ho['gamma'],
                            min_child_weight=ho['min_child_weight'],
                            max_delta_step=ho['max_delta_step'],
                            subsample=ho['subsample'],
                            colsample_bytree=ho['colsample_bytree'],
                            scale_pos_weight=ho['scale_pos_weight'],
                             random_state=42)

def _build_Catboost(ho):
    return CatBoostClassifier(max_depth= int(ho['max_depth']),
                                    learning_rate=ho['learning_rate'],
                                    n_estimators=100,
                                    min_child_samples = int(ho['min_child_samples']),
                                    subsample=ho['subsample'],
                                    colsample_bylevel=ho['colsample_bylevel'],
                                    scale_pos_weight=ho['scale_pos_weight'],
                                    logging_level="Silent", random_state=42)


# model -> (hyperparameter-file prefix, builder, output-file prefix)
# NOTE: the hp-file prefix differs from the arg name (rf_ho / xgb_ho / catboost_ho).
MODELS = {
    'LR':       dict(hp='LR_ho',       build=_build_LR,       out='shap_values_LR'),
    'RF':       dict(hp='rf_ho',       build=_build_RF,       out='shap_values_rf'),
    'XGB':      dict(hp='xgb_ho',      build=_build_XGB,      out='shap_values_xgb'),
    'Catboost': dict(hp='catboost_ho', build=_build_Catboost, out='shap_values_catboost'),
}

parser = argparse.ArgumentParser(description='30-iteration ML SHAP export (hr / nonhr)')
parser.add_argument('hr', choices=['hr', 'nonhr'], help='risk group: hr or nonhr')
parser.add_argument('model', choices=list(MODELS), help='model: LR, RF, XGB or Catboost')
args = parser.parse_args()

cfg = MODELS[args.model]
BG_K = 1000
save_dir = f'Data_Manuscript/Revision/shap/{args.hr}/{args.model}'
os.makedirs(save_dir, exist_ok=True)

for i in range(1, 30 + 1):

    X_train, X_test, y_train, y_test = load_iteration(i, args.hr)

    with open(f'Data_Manuscript/{args.hr}/hyperparameters/{args.model}/{cfg["hp"]}_{i}.json') as f:
        ho = json.load(f)

    model = cfg['build'](ho)                     # the only part that differs per model
    model.fit(X_train, y_train.values.ravel())

    predict_proba_function = lambda X: model.predict_proba(X)[:, 1]
    explainer = shap.KernelExplainer(predict_proba_function, shap.sample(X_train, BG_K))
    shap_values = explainer.shap_values(X_test)

    with open(os.path.join(save_dir, f'{cfg["out"]}_{i}.pkl'), 'wb') as file:
        pickle.dump(shap_values, file)

    print(f'[{args.model}] iteration {i}/30 saved', flush=True)

print(f'[{args.model}] done ->', save_dir)
