COMMON_LGC_BASIS = 'Renewable generation (storage-adjusted)'

def renewable_lgc_factors(mlf, charge_efficiency, discharge_efficiency):

    return mlf, 1.0 - (1.0 - mlf) * charge_efficiency * discharge_efficiency
