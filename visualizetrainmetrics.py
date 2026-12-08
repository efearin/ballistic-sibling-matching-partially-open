import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import pandas as pd
import plotly.express as px
import os
import pickle

"""
trainid içindeki results_tmp.csv dosyasının görselleştirmesini sağlar
train devam ederken de realtime görseller takip edilebilir
"""

#contollables
trainid = "2020"
isrealtime = True # true ise csv dosyası güncellemelerini görür yoksa çalıştırıldığı andaki halini kullanır
addnormalizednumhold=True #train_numdisthold ve train_nummargindisthold değerleri sayı direkt batch içinde kaç tane tutuyor
#bunların batch size'a bölünmüş normalize edilmiş hallerini de ekle demek bu
#end

def readcsv():
    if isrealtime: df = pd.read_csv(os.path.dirname(os.path.abspath(__file__))+f"/results/{trainid}/result/results_tmp.csv")
    else: df = pd.read_csv(os.path.dirname(os.path.abspath(__file__))+f"/results/{trainid}/result/results.csv")
    try:
        df['losstype'] = df['losstype'].apply(lambda x: 0 if x == 'contrastive' else 1)
        df.rename(columns={'losstype': 'isTriplet'}, inplace=True)
    except:
        pass
    return df

def normalizenumhold(df):
    path = os.path.dirname(os.path.abspath(__file__)) + f"/results/{trainid}/conf.conf"
    with open(path, 'rb') as file:conf = pickle.load(file)
    if "train_numdisthold" in df.columns: df["train_disthold"] = df["train_numdisthold"]/conf["dataset_batch"]
    if "train_nummargindisthold" in df.columns: df["train_margindisthold"] = df["train_nummargindisthold"] / conf["dataset_batch"]
    return df

initialdf = readcsv()
if addnormalizednumhold: df = normalizenumhold(initialdf)

# "epoch" dışındaki sütunları seçilebilir hale getirmek için liste oluştur
columns = [col for col in initialdf.columns if col != "epoch"]

# Sütunları gruplara ayır
train_columns = [col for col in initialdf.columns if col.startswith("train_")]
val_columns = [col for col in initialdf.columns if col.startswith("val_")]
#test_columns = [col for col in initialdf.columns if col.startswith("test_")]
test_columns = [col.replace("val_", "test_", 1) for col in val_columns] #yukarıdaki gibi yaparsan sıra aynı olmaz kontrolü zor olur, bu şekilde val ve test aynı sırada olur
remaining_columns = [col for col in initialdf.columns if not (col.startswith("train_") or col.startswith("val_") or col.startswith("test_") or col == "epoch")]

# Dash uygulaması oluştur
app = dash.Dash(__name__)

# Layout
app.layout = html.Div([
    html.H1(f"Trainid = {trainid}", style={'fontSize': '20px'}),

    html.Br(),

    html.Div([
        html.Label(html.B("Remaining")),
        dcc.Checklist(
            id='remaining-columns',
            options=[{'label': col, 'value': col} for col in remaining_columns],
            value=[],
            inline=True
        ),
    ]),

    html.Br(),

    html.Div([
        html.Label(html.B("Train")),
        dcc.Checklist(
            id='train-columns',
            options=[{'label': col, 'value': col} for col in train_columns],
            value=[],
            inline=True
        ),
    ]),

    html.Br(),

    html.Div([
        html.Label(html.B("Validation")),
        dcc.Checklist(
            id='val-columns',
            options=[{'label': col, 'value': col} for col in val_columns],
            value=[],
            inline=True
        ),
    ]),

    html.Br(),

    html.Div([
        html.Label(html.B("Test")),
        dcc.Checklist(
            id='test-columns',
            options=[{'label': col, 'value': col} for col in test_columns],
            value=[],
            inline=True
        ),
    ]),

    dcc.Graph(id='dynamic-graph')
])


# Callback: Seçilen sütunlara göre grafik güncelle
@app.callback(
    Output('dynamic-graph', 'figure'),
    [
        Input('remaining-columns', 'value'),
        Input('train-columns', 'value'),
        Input('val-columns', 'value'),
        Input('test-columns', 'value')
    ]
)
def update_graph(remaining, train, val, test):
    df = initialdf
    if isrealtime:
        # CSV'yi her callback çağrısında yeniden oku
        df = readcsv()
        if addnormalizednumhold: df = normalizenumhold(df)

    # Tüm seçili sütunları birleştir
    selected_columns = remaining + train + val + test
    if not selected_columns:
        # Hiçbir sütun seçilmediyse boş bir grafik döndür
        return px.line(title="select something!")

    # Seçilen sütunları epoch'a göre çiz
    fig = px.line(df, x="epoch", y=selected_columns, title="selecteds through epochs")
    fig.update_layout(yaxis_title= "Value",#"Değer",
                      xaxis_title="Epoch",
                      height=600, # Grafiğin yüksekliği (piksel cinsinden)

                        #bu alttakiler yayında font küçük diye eklendi burdan oyna işte
                        xaxis = dict(
                            tickfont=dict(size=18),  # X eksenindeki sayıların boyutu (Epoch)
                            title_font=dict(size=18)  # X ekseni başlığının boyutu (Epoch yazısı)
                        ),
                        yaxis = dict(
                            tickfont=dict(size=18),  # Y eksenindeki sayıların boyutu (Value)
                            title_font=dict(size=18)  # Y ekseni başlığının boyutu (Value yazısı)
                        ),
                        legend = dict(
                            font=dict(size=14)  # Sağdaki lejant (etiket) yazılarının boyutu
                        )


                      )
    return fig


# Uygulamayı çalıştır
if __name__ == '__main__':
    app.run(debug=True)
    #app.run_server(debug=True)