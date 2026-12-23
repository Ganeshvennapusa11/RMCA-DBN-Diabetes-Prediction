import unittest
import numpy as np
import pandas as pd
import torch
from model.neural_candidates import TabularEncoder, QuantileResidualNet, SplineInteractionNet


class CandidateTests(unittest.TestCase):
    def test_encoder_unknown_and_out_of_range(self):
        train = pd.DataFrame(dict(age=[20,40], bmi=[20,30], HbA1c_level=[4,5], blood_glucose_level=[90,100],
                                  gender=['male','female'], smoking_history=['never','former'], hypertension=[0,1], heart_disease=[0,0]))
        enc = TabularEncoder().fit(train)
        val = train.iloc[:1].assign(age=99, gender='unknown')
        x = enc.transform(train)
        z = enc.transform(val)
        self.assertEqual(x.shape[1],z.shape[1])
        self.assertTrue(np.all((z>=0)&(z<=1)))
        for model in (QuantileResidualNet(x.shape[1]), QuantileResidualNet(x.shape[1], True), SplineInteractionNet(x.shape[1])):
            self.assertEqual(tuple(model(torch.from_numpy(z)).shape),(1,))


if __name__=='__main__': unittest.main()
