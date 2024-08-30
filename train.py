from pathlib import Path
import json
import numpy as np
import pandas as pd
out = Path('output')
out.mkdir(exist_ok=True)
scores = {}
def log(name, value):
    scores[name] = float(value)
    print(name,round(value,7))
from sklearn.metrics import roc_auc_score, matthews_corrcoef, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
# %% Check source schema | Проверка структуры
sample = pd.read_csv('data/sample_submission.csv')
target = sample.columns[1]
cols = list(pd.read_csv('data/test.csv',nrows=0))[1:]
assert set(pd.read_csv('data/train.csv',nrows=0)) == set(cols+['id',target])
print(target,len(sample))
# %% Sample across the entire archive | Случайная выборка по всему файлу
size = 3116945
take = np.zeros(size,dtype=bool)
take[np.random.default_rng(77).choice(size,500000,replace=False)] = True
parts = []
for block in pd.read_csv('data/train.csv',chunksize=150000,low_memory=False):
    parts.append(block.loc[take[block.index]].copy())
assert block.index[-1]+1 == size
train = pd.concat(parts,ignore_index=True)
del parts, block
print(train.shape)
# %% Verify row identifiers | Проверка ID
assert train.id.is_unique and sample.id.is_unique
assert not train.id.isin(sample.id).any()
print('OK')
# %% Define the positive label | Положительный класс
y = (train[target] == 'p').astype(int)
assert train[target].nunique()==2 and y.nunique()==2
# %% Reserve stratified subsets | Стратификация
def split(rows,seed):
    return train_test_split(rows,test_size=.2,stratify=y.loc[rows],random_state=seed)
dev,hold = split(train.index,74)
fit,val = split(dev,75)
print(len(fit),len(val),len(hold))
# %% Count positive examples | Частота класса
print(y.loc[fit].value_counts(normalize=True))
# %% Inspect missing values | Доля пропусков
print(train.loc[fit,cols].isna().mean())
# %% Audit repeated patterns | Повторы признаков
print(train.loc[fit,cols].duplicated().sum())
# %% Specify continuous inputs | Числовые признаки
numeric = ['cap-diameter', 'stem-height', 'stem-width']
print(train.loc[fit,numeric].describe())
# %% Learn frequent levels | Отбор частых категорий
def mappings(rows):
    maps = {}
    for c in cols:
        if c not in numeric:
            counts = train.loc[rows,c].astype(str).value_counts()
            maps[c] = {v:i+1 for i,v in enumerate(counts[counts>=25].index[:150])}
    return maps
maps = mappings(fit)
print({k:len(v) for k,v in maps.items()})
# %% Encode unseen values | Кодирование новых значений
def encode(frame,maps):
    x = pd.DataFrame(index=frame.index)
    for c in cols:
        if c in numeric:
            x[c] = pd.to_numeric(frame[c],errors='coerce').fillna(-1)
        else:
            x[c] = frame[c].astype(str).map(maps[c]).fillna(0)
    return x.astype('float32')
X = encode(train,maps)
print(X.shape)
# %% Define validation score | Метрика сравнения
def metric(rows,p,t=.5):
    return matthews_corrcoef(y.loc[rows],p>=t)
preds = {}
def record(name,p):
    preds[name] = p
    log(name,metric(val,p))
# %% Constant probability | Константный прогноз
record('prior',np.full(len(val),y.loc[fit].mean()))
# %% Estimate smoothed rates | Сглаживание частот
def probe(c):
    a = X.loc[fit,c]
    b = X.loc[val,c]
    if c in numeric:
        edges = np.unique(np.quantile(a,np.linspace(0,1,21)))
        a,b = np.digitize(a,edges),np.digitize(b,edges)
    g = y.loc[fit].groupby(a).agg(['sum','size'])
    rate = (g['sum']+30*y.loc[fit].mean())/(g['size']+30)
    return pd.Series(b).map(rate).fillna(y.loc[fit].mean()).to_numpy()
# %% Measure cap-diameter alone | Отдельная оценка cap-diameter
record('only_cap-diameter',probe('cap-diameter'))
# %% Measure cap-shape alone | Отдельная оценка cap-shape
record('only_cap-shape',probe('cap-shape'))
# %% Measure cap-surface alone | Отдельная оценка cap-surface
record('only_cap-surface',probe('cap-surface'))
# %% Measure cap-color alone | Отдельная оценка cap-color
record('only_cap-color',probe('cap-color'))
# %% Measure does-bruise-or-bleed alone | Отдельная оценка does-bruise-or-bleed
record('only_does-bruise-or-bleed',probe('does-bruise-or-bleed'))
# %% Measure gill-attachment alone | Отдельная оценка gill-attachment
record('only_gill-attachment',probe('gill-attachment'))
# %% Measure gill-spacing alone | Отдельная оценка gill-spacing
record('only_gill-spacing',probe('gill-spacing'))
# %% Measure gill-color alone | Отдельная оценка gill-color
record('only_gill-color',probe('gill-color'))
# %% Measure stem-height alone | Отдельная оценка stem-height
record('only_stem-height',probe('stem-height'))
# %% Measure stem-width alone | Отдельная оценка stem-width
record('only_stem-width',probe('stem-width'))
# %% Measure stem-root alone | Отдельная оценка stem-root
record('only_stem-root',probe('stem-root'))
# %% Measure stem-surface alone | Отдельная оценка stem-surface
record('only_stem-surface',probe('stem-surface'))
# %% Measure stem-color alone | Отдельная оценка stem-color
record('only_stem-color',probe('stem-color'))
# %% Measure veil-type alone | Отдельная оценка veil-type
record('only_veil-type',probe('veil-type'))
# %% Measure veil-color alone | Отдельная оценка veil-color
record('only_veil-color',probe('veil-color'))
# %% Measure has-ring alone | Отдельная оценка has-ring
record('only_has-ring',probe('has-ring'))
# %% Measure ring-type alone | Отдельная оценка ring-type
record('only_ring-type',probe('ring-type'))
# %% Measure spore-print-color alone | Отдельная оценка spore-print-color
record('only_spore-print-color',probe('spore-print-color'))
# %% Measure habitat alone | Отдельная оценка habitat
record('only_habitat',probe('habitat'))
# %% Measure season alone | Отдельная оценка season
record('only_season',probe('season'))
# %% Rank individual predictors | Сравнение отдельных признаков
print(sorted(scores.items(),key=lambda x:-x[1])[:5])
# %% Fit comparable models | Общий цикл обучения
models = {}
def run(name,model):
    models[name] = model
    model.fit(X.loc[fit],y.loc[fit])
    record(name,model.predict_proba(X.loc[val])[:,1])
# %% Standardize for logistic regression | Логистическая регрессия
run('logit',make_pipeline(StandardScaler(),LogisticRegression(max_iter=300)))
# %% Limit tree depth | Малая глубина
run('tree4',DecisionTreeClassifier(max_depth=4,random_state=7))
# %% Allow finer splits | Углубление дерева
run('tree9',DecisionTreeClassifier(max_depth=9,min_samples_leaf=25,random_state=7))
# %% Test smaller leaves | Малые листья
run('tree16',DecisionTreeClassifier(max_depth=16,min_samples_leaf=8,random_state=7))
# %% Randomize thresholds | Случайные пороги
run('extra',ExtraTreesClassifier(n_estimators=24,min_samples_leaf=5,random_state=7))
# %% Set boosting defaults | Параметры бустинга
def boost(leaves,steps,rate=.12,cat=False,l2=0):
    return HistGradientBoostingClassifier(max_leaf_nodes=leaves,max_iter=steps,learning_rate=rate,
        categorical_features=[c not in numeric for c in cols] if cat else None,
        l2_regularization=l2,early_stopping=False,random_state=7)
# %% Boost small trees | Бустинг малых деревьев
run('small',boost(7,55))
# %% Expand leaf budget | Увеличение числа листьев
run('medium',boost(31,75))
# %% Learn deeper interactions | Сложные взаимодействия
run('wide',boost(63,100))
# %% Treat levels as categories | Категориальные разбиения
run('cat',boost(31,80,.12,True))
# %% Penalize leaf scores | Регуляризация листьев
run('l2',boost(31,80,.12,True,5))
# %% Slow the learning rate | Уменьшение шага
run('slow',boost(63,140,.08,True,2))
# %% Blend numeric and categorical splits | Смешивание разбиений
mix = {'pair':['wide','slow']}
record('pair',np.mean([preds[n] for n in mix['pair']],axis=0))
# %% Include randomized trees | Добавление случайных деревьев
mix['three'] = ['cat','extra','slow']
record('three',np.mean([preds[n] for n in mix['three']],axis=0))
# %% Select a refit candidate | Выбор кандидата
best = max([*models,*mix],key=scores.get)
chosen = mix.get(best,[best])
print(best,chosen)
# %% Inspect decision thresholds | Проверка порогов
grid = np.arange(30,71,2)/100
mcc = [matthews_corrcoef(y.loc[val],preds[best]>=t) for t in grid]
threshold = grid[np.argmax(mcc)]
print(threshold,max(mcc))
# %% Inspect validation confusion | Матрица ошибок
print(confusion_matrix(y.loc[val],preds[best]>=threshold))
# %% Refit the selected estimators | Повторное обучение
def refit(rows):
    mapping = mappings(rows)
    x = encode(train.loc[rows],mapping)
    for n in chosen:
        models[n].fit(x,y.loc[rows])
    return mapping

def infer(data,mapping):
    x = encode(data,mapping)
    return np.mean([models[n].predict_proba(x)[:,1] for n in chosen],axis=0)
# %% Evaluate the reserved sample | Отложенная проверка
mapping = refit(dev)
p = infer(train.loc[hold],mapping)
log('holdout',metric(hold,p,threshold))
# %% Diagnose held-out errors | Анализ ошибок
print(confusion_matrix(y.loc[hold],p>=threshold))
# %% Train on the full sample | Обучение на всей выборке
mapping = refit(train.index)
# %% Stream all test rows | Прогноз по блокам
def stream():
    for frame in pd.read_csv('data/test.csv',chunksize=150000,low_memory=False):
        assert frame.id.equals(sample.loc[frame.index,'id'])
        yield infer(frame,mapping)
test_p = np.concatenate(list(stream()))
print(len(test_p),test_p.mean())
# %% Validate predictions | Проверка прогнозов
assert len(test_p)==len(sample) and ((test_p>=0)&(test_p<=1)).all()
# %% Export in template order | Экспорт по шаблону
sample[target] = np.where(test_p>=threshold,'p','e')
sample.to_csv(out/'submission.csv',index=False)
# %% Save the experiment log | Сохранение журнала
(out/'trials.json').write_text(json.dumps(scores,indent=2)+'\n')
print(len(scores))
