import unittest
import numpy as np
import pandas as pd
from model.evaluation import (normalize, split_data, make_preprocessor, NUMERIC,
                              metrics, threshold, fit_rbm_stack)


class EvaluationTests(unittest.TestCase):
    def test_group_split_no_lab_overlap(self):
        rows = []
        for i in range(1000):
            for glucose in (100, 180):
                rows.append(dict(gender='Male', smoking_history='never', hypertension=i%2,
                                 heart_disease=0, age=i, bmi=25., HbA1c_level=6.,
                                 blood_glucose_level=glucose, diabetes=i%2))
        data = normalize(pd.DataFrame(rows))
        tr, va, te = split_data(data)
        self.assertFalse(set(data.iloc[tr].age) & set(data.iloc[te].age))
        self.assertFalse(set(data.iloc[tr].age) & set(data.iloc[va].age))
        self.assertFalse(set(data.iloc[va].age) & set(data.iloc[te].age))

    def test_unknown_category(self):
        data = pd.DataFrame(dict(gender=['male','female'], smoking_history=['never','former'],
                                 hypertension=[0,1], heart_disease=[0,0], age=[20,40], bmi=[23,25],
                                 HbA1c_level=[5.,6.],blood_glucose_level=[100,120]))
        prep = make_preprocessor(NUMERIC)
        train = prep.fit_transform(data)
        held = data.iloc[:1].assign(gender='unseen')
        self.assertEqual(prep.transform(held).shape,(1,train.shape[1]))

    def test_threshold_metrics(self):
        y=np.array([0,0,1,1]); prob=np.array([.01,.1,.3,.4])
        cut=threshold(y,prob)
        self.assertEqual(metrics(y,prob,cut)['f1'],1.)

    def test_rbm_out_of_range_input(self):
        rng=np.random.default_rng(42)
        tr=rng.random((40,8)).astype(np.float32)
        _,v,t,scaler,_=fit_rbm_stack(tr,np.full((2,8),-1,dtype=np.float32),np.full((2,8),2,dtype=np.float32),42,1)
        self.assertTrue(np.all((v>=0)&(v<=1)))
        self.assertTrue(np.all((t>=0)&(t<=1)))
        self.assertTrue(np.all(scaler.transform([[2]*8])<=1))


if __name__=='__main__': unittest.main()
