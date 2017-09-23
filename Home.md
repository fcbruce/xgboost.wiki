## More Dependence
boost  
`brew install boost`

## Install  
`git clone https://github.com/fcbruce/xgboost.git lxgboost`  
`cd lxgboost; ./build_lgbt.sh python3`

## Walk Through  
```
import lxgboost as lgbt
import pandas as pd
import numpy as np

data_path = './data/sample.csv'
feature_path = './data/sample_features.csv'
label_path = './data/sample_label.csv'

features = pd.read_csv(feature_path)['feature_name'].values
label = pd.read_csv(label_path)

y = np.array(label['label'], dtype=np.float32)

d_lgbt = lgbt.DMatrix(data_path, feature_names=features, label=y, missing=np.nan, csv=True)

print(d_lgbt.num_row(), d_lgbt.num_col())

params = {
    "objective": "binary:logitraw",
    "eta": 0.001,
    "max_depth": 3,
    "eval_metric": "auc",
    "min_child_weight": 0,
    "nthread": 8,
    "alpha": 0,
    "lambda": 0,
  }

num_round = 2

lgbt_model = lgbt.train(params, d_lgbt, num_round)

pred_lgbt = lgbt_model.predict(d_lgbt)

print(pred_lgbt)
```

sample_features.csv
```
feature_name
f1
f2
f0
f7
f8
f9
```

sample.csv
```
f0,f1,f2,f3,f4,f5,f6,f7,f8,f9
0,1,,3,4,,6,7,8,
9,,,6,5,4,3,,1,0
3,3,,1,2,,5,6,7,2
```

sample_label.csv
```
label
1
1
0
```