#Each pollutant has their own breakpoints depending on the pollutant's constant (Differing ranges)

pm10Breakpoints = [
    {"bpLow": 0.0,   "bpHigh": 54.0,  "indexLow": 0.0,   "indexHigh": 50.0},
    {"bpLow": 54.0,  "bpHigh": 154.0, "indexLow": 50.0,  "indexHigh": 100.0},
    {"bpLow": 154.0, "bpHigh": 254.0, "indexLow": 100.0, "indexHigh": 150.0},
    {"bpLow": 254.0, "bpHigh": 354.0, "indexLow": 150.0, "indexHigh": 200.0},
    {"bpLow": 354.0, "bpHigh": 424.0, "indexLow": 200.0, "indexHigh": 300.0},
    {"bpLow": 424.0, "bpHigh": 604.0, "indexLow": 300.0, "indexHigh": 500.0}
]

pm2_5Breakpoints = [
    {"bpLow": 0.0,   "bpHigh": 9.0,   "indexLow": 0.0,   "indexHigh": 50.0},
    {"bpLow": 9.0,   "bpHigh": 35.4,  "indexLow": 50.0,  "indexHigh": 100.0},
    {"bpLow": 35.4,  "bpHigh": 55.4,  "indexLow": 100.0, "indexHigh": 150.0},
    {"bpLow": 55.4,  "bpHigh": 125.4, "indexLow": 150.0, "indexHigh": 200.0},
    {"bpLow": 125.4, "bpHigh": 225.4, "indexLow": 200.0, "indexHigh": 300.0},
    {"bpLow": 225.4, "bpHigh": 325.4, "indexLow": 300.0, "indexHigh": 500.0}
]


ozoneBreakpoints = [
    {"bpLow": 0.000, "bpHigh": 0.054, "indexLow": 0.0,   "indexHigh": 50.0},
    {"bpLow": 0.054, "bpHigh": 0.070, "indexLow": 50.0,  "indexHigh": 100.0},
    {"bpLow": 0.070, "bpHigh": 0.085, "indexLow": 100.0, "indexHigh": 150.0},
    {"bpLow": 0.085, "bpHigh": 0.105, "indexLow": 150.0, "indexHigh": 200.0},
    {"bpLow": 0.105, "bpHigh": 0.200, "indexLow": 200.0, "indexHigh": 300.0}
]


nitrogen_dioxideBreakpoints = [
    {"bpLow": 0.0,    "bpHigh": 53.0,   "indexLow": 0.0,   "indexHigh": 50.0},
    {"bpLow": 53.0,   "bpHigh": 100.0,  "indexLow": 50.0,  "indexHigh": 100.0},
    {"bpLow": 100.0,  "bpHigh": 360.0,  "indexLow": 100.0, "indexHigh": 150.0},
    {"bpLow": 360.0,  "bpHigh": 649.0,  "indexLow": 150.0, "indexHigh": 200.0},
    {"bpLow": 649.0,  "bpHigh": 1249.0, "indexLow": 200.0, "indexHigh": 300.0},
    {"bpLow": 1249.0, "bpHigh": 2049.0, "indexLow": 300.0, "indexHigh": 500.0}
]


carbon_monoxideBreakpoints = [
    {"bpLow": 0.0,  "bpHigh": 4.4,  "indexLow": 0.0,   "indexHigh": 50.0},
    {"bpLow": 4.4,  "bpHigh": 9.4,  "indexLow": 50.0,  "indexHigh": 100.0},
    {"bpLow": 9.4,  "bpHigh": 12.4, "indexLow": 100.0, "indexHigh": 150.0},
    {"bpLow": 12.4, "bpHigh": 15.4, "indexLow": 150.0, "indexHigh": 200.0},
    {"bpLow": 15.4, "bpHigh": 30.4, "indexLow": 200.0, "indexHigh": 300.0},
    {"bpLow": 30.4, "bpHigh": 50.4, "indexLow": 300.0, "indexHigh": 500.0}
]



sulphur_dioxideBreakpoints = [
    {"bpLow": 0.0,   "bpHigh": 35.0,   "indexLow": 0.0,   "indexHigh": 50.0},
    {"bpLow": 35.0,  "bpHigh": 75.0,   "indexLow": 50.0,  "indexHigh": 100.0},
    {"bpLow": 75.0,  "bpHigh": 185.0,  "indexLow": 100.0, "indexHigh": 150.0},
    {"bpLow": 185.0, "bpHigh": 304.0,  "indexLow": 150.0, "indexHigh": 200.0},
    {"bpLow": 304.0, "bpHigh": 604.0,  "indexLow": 200.0, "indexHigh": 300.0},
    {"bpLow": 604.0, "bpHigh": 1004.0, "indexLow": 300.0, "indexHigh": 500.0}
]



def subIndexValue(pollutant, breakpoints):

    if pollutant < breakpoints[0]["bpLow"]:
        pollutant = breakpoints[0]["bpLow"]


    for breakpoint in breakpoints:


        if breakpoint["bpLow"] <= pollutant <= breakpoint["bpHigh"]:
            bpLow = breakpoint["bpLow"]
            bpHigh = breakpoint["bpHigh"]
            indexLow = breakpoint["indexLow"]
            indexHigh = breakpoint["indexHigh"]



            #The formula for AQI
            subIndexAQI = ((indexHigh - indexLow) / (bpHigh - bpLow)) * (pollutant - bpLow) + indexLow

            
            return subIndexAQI


    return float(breakpoints[-1]["indexHigh"])