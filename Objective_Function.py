import numpy as np
from Global_Vars import Global_Vars
from Model_CL_AMHCA_MGNet import Model_CL_AMHCA_MGNet


def objfun_Cls(Soln):
    Feat = Global_Vars.Feat
    Tar = Global_Vars.Target
    learnper = round(Feat.shape[0] * 0.75)
    Train_Data, Train_Target = Feat[:learnper], Tar[:learnper]
    Test_Data, Test_Target = Feat[learnper:], Tar[learnper:]
    Soln = np.asarray(Soln, dtype=float)
    if Soln.ndim == 2:
        Fitn = np.zeros(Soln.shape[0])
        for i in range(Soln.shape[0]):
            Fitn[i] = objfun_Cls(Soln[i, :])
        return Fitn
    sol = Soln
    Eval, _ = Model_CL_AMHCA_MGNet(Train_Data, Train_Target, Test_Data, Test_Target, sol, Epoch=None)
    MCC = Eval[13]
    FOR = Eval[14]
    Fitn = (1 / MCC) + FOR
    return Fitn
