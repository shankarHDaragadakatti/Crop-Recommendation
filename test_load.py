
import sys
print("Python executable:", sys.executable)
try:
    import flask
    print("flask imported")
    import numpy
    print("numpy imported")
    import pandas
    print("pandas imported")
    import sklearn
    print("sklearn imported")
    import pickle
    print("pickle imported")
except ImportError as e:
    print(f"ImportError: {e}")

try:
    print("Loading model.pkl...")
    model = pickle.load(open('model.pkl','rb'))
    print("model.pkl loaded")
    
    print("Loading standscaler.pkl...")
    sc = pickle.load(open('standscaler.pkl','rb'))
    print("standscaler.pkl loaded")
    
    print("Loading minmaxscaler.pkl...")
    mx = pickle.load(open('minmaxscaler.pkl','rb'))
    print("minmaxscaler.pkl loaded")
except Exception as e:
    print(f"Error loading pickle files: {e}")
