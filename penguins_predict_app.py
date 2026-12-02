import pickle
from flask import Flask, jsonify, request
from penguins_predict_service import predict_single

app = Flask('penguins-predict')

models = {}
for name in ['regresion-logistica', 'svm', 'arbol-decision', 'knn']:
    with open('models/' + name + '.pck', 'rb') as f:
        models[name] = pickle.load(f)


def predict(name):
    penguin = request.get_json()
    dv, sc, model = models[name]
    return jsonify(predict_single(penguin, dv, sc, model))


@app.route('/predict/regresion-logistica', methods=['POST'])
def predict_lr():
    return predict('regresion-logistica')


@app.route('/predict/svm', methods=['POST'])
def predict_svm():
    return predict('svm')


@app.route('/predict/arbol-decision', methods=['POST'])
def predict_tree():
    return predict('arbol-decision')


@app.route('/predict/knn', methods=['POST'])
def predict_knn():
    return predict('knn')


if __name__ == '__main__':
    app.run(debug=True, port=8000)
