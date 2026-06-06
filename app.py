import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import seaborn as sns

data_casas = pd.read_csv('house_prices.csv')

# Selección de las características con interés predictivo
features_dataCasas = [
    'id','date','price','bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors', 
    'view', 'grade', 'sqft_above', 'sqft_basement', 'yr_built', 
    'yr_renovated', 'zipcode', 'lat', 'long', 'sqft_living15', 
    'sqft_lot15', 'waterfront', 'condition'
]

features_selecionadas = [
    'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors', 
    'view', 'grade', 'sqft_above', 'sqft_basement', 'yr_built', 
    'yr_renovated', 'zipcode', 'lat', 'long', 'sqft_living15', 
    'sqft_lot15', 'waterfront', 'condition'
]

def fase1_analisis_columnas():
    print("\nFASE 1: DataFrame de Análisis de Características (Features)")
    
    dt_casa_analisis = pd.DataFrame({
        'Feature / Columna': features_dataCasas,
        'Tipo de Dato (Dtype)': [data_casas[col].dtype for col in features_dataCasas],
        'Valor: No Nulos': [data_casas[col].count() for col in features_dataCasas],
        'Valor Mínimo': [data_casas[col].min() for col in features_dataCasas],
        'Valor Máximo': [data_casas[col].max() for col in features_dataCasas]
    })
    analisis_data_casas = pd.DataFrame({
        'Feature / Columna': features_selecionadas,
        'Tipo de Dato (Dtype)': [data_casas[col].dtype for col in features_selecionadas],
        'Valor: No Nulos': [data_casas[col].count() for col in features_selecionadas],
        'Valor Mínimo': [data_casas[col].min() for col in features_selecionadas],
        'Valor Máximo': [data_casas[col].max() for col in features_selecionadas]
    })
    
    print(dt_casa_analisis.to_string())
    print("\n-----------------------------")
    print(analisis_data_casas.to_string())


def fase2_escalado_y_visualizacion():
    print("\nFASE 2: Escalamiento de Datos y Visualización")
    global data_casas
    data_casas = data_casas[data_casas['bedrooms'] <= 20] #Eliminar la casa con 33 dormitorios
    
    limite_sqft_lot = data_casas['sqft_lot'].quantile(0.99) #sqft_lot al percentil 99
    data_casas['sqft_lot'] = data_casas['sqft_lot'].clip(upper=limite_sqft_lot)

    data_casas['waterfront'] = data_casas['waterfront'].map({'Y': 1, 'N': 0}) 
    data_casas['condition'] = data_casas['condition'].map({'Poor': 1, 'Fair': 2, 'Average': 3, 'Good': 4, 'Very Good': 5})

    #Se asume la fecha venta es 2015 para reajustar las fechas
    año_venta = 2015
    data_casas['age'] = año_venta - data_casas['yr_built']
    data_casas['was_renovated'] = (data_casas['yr_renovated'] > 0).astype(int) #Binario 0 = No se ha renovado
    data_casas['yr_since_renov'] = año_venta - data_casas['yr_renovated']
    data_casas.loc[data_casas['yr_renovated'] == 0 , 'yr_since_renov'] = data_casas['age'] #Si no se renovo, antiguedad total
    
    zip_dummies = pd.get_dummies(data_casas['zipcode'], prefix='zip', drop_first=True)
    data_casas = pd.concat([data_casas.drop(columns=['zipcode']), zip_dummies], axis=1)

    features_numericas = [
    'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot', 'floors', 
    'view', 'grade', 'sqft_above', 'sqft_basement', 'lat', 'long', 
    'sqft_living15', 'sqft_lot15', 'waterfront', 'condition', 
    'age', 'was_renovated', 'yr_since_renov'
    ]

    dummy_cols = [col for col in data_casas.columns if col.startswith('zip_')]
    features_final = features_numericas + dummy_cols

    X = data_casas[features_final]

    y = data_casas['price']
    
    # Separación entre datos de entrenamiento(80%) y prueba(20%)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=45)
    
    # Normalización Z-score
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[features_numericas] = scaler.fit_transform(X_train[features_numericas])
    X_test_scaled[features_numericas] = scaler.transform(X_test[features_numericas])

    # 1. Distribución del precio (original y log)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(y_train, bins=50, edgecolor='black')
    axes[0].set_title('Distribución de price (train)')
    axes[1].hist(np.log(y_train), bins=50, edgecolor='black')  
    axes[1].set_title('Distribución de log(price) (train)')
    plt.tight_layout()
    plt.show()

    # 2. Mapa de calor de correlaciones (solo variables numéricas del train)
    plt.figure(figsize=(14, 10))
    # Unimos X_train (sin dummies) y log_price para la correlación
    corr_data = X_train[features_numericas].copy()
    corr_data['log_price'] = np.log(y_train)
    sns.heatmap(corr_data.corr(), annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
    plt.title('Matriz de correlación (variables numéricas + log_price)')
    plt.show()

    # 3. Dispersión de variables clave vs precio
    features_scatter = ['sqft_living', 'grade', 'sqft_above', 'bathrooms', 'waterfront', 'age']
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for ax, feat in zip(axes.flat, features_scatter):
        ax.scatter(X_train[feat], np.log(y_train), alpha=0.3, s=5)
        ax.set_xlabel(feat)
        ax.set_ylabel('log(price)')
        ax.set_title(f'log(price) vs {feat}')
    plt.tight_layout()
    plt.show()

    # 4. Mapa geográfico (coordenadas coloreadas por precio)
    plt.figure(figsize=(10, 8))
    sc = plt.scatter(X_train['long'], X_train['lat'], c=np.log(y_train), cmap='viridis', alpha=0.5, s=5)
    plt.colorbar(sc, label='log(price)')
    plt.xlabel('Longitud')
    plt.ylabel('Latitud')
    plt.title('Precio en función de la ubicación')
    plt.show()

    # 5. Boxplot sobre las características Z-score
    features_plot = ['bedrooms', 'sqft_living', 'sqft_lot', 'grade']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    X_train[features_plot].boxplot(ax=ax1)
    ax1.set_title('Distribución Original')
    ax1.set_ylabel('Valores Originales')    
    X_train_scaled[features_plot].boxplot(ax=ax2)
    ax2.set_title('Distribución Misma Escala - Z-Score')
    ax2.set_ylabel('Valores Escalados')
    plt.tight_layout()
    plt.show()

    
    return X_train_scaled, X_test_scaled, y_train, y_test


def fase3_regresiones_relevantes(X_train_scaled, X_test_scaled, y_train, y_test):
    print("\nFASE 3: Pruebas de Regresión Lineal por Característica")

    features_scatter = ['sqft_living', 'grade', 'sqft_above', 'bathrooms', 'waterfront', 'age']
    colores = ['royalblue', 'forestgreen', 'darkred', 'purple', 'teal', 'darkorange']
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    print(f"{'Característica Evaluada':<23} | {'Peso (w)':<12} | {'Intercepto (b)':<14} | {'RMSE de Prueba':<15}")
    print("-" * 100)
    
    for idx, (feat, col) in enumerate(zip(features_scatter, colores)):
        X_tr = X_train_scaled[[feat]]
        X_te = X_test_scaled[[feat]]
        
        lr = LinearRegression(fit_intercept=True)
        lr.fit(X_tr, y_train)
        
        # Realizar predicciones sobre el conjunto de prueba
        y_pred = lr.predict(X_te)
        
        # Cálculo de la RMSE en Dólares
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        w = lr.coef_[0]
        b = lr.intercept_
        
        print(f"{feat:<23} | {w:12.2f} | {b:14.2f} | ${rmse:,.2f}")
        
        ax = axes[idx]
        
        # Muestra aleatoria
        np.random.seed(45)
        sample_indices = np.random.choice(X_te.index, size=400, replace=False)
        
        # Graficar los puntos reales de prueba
        ax.scatter(X_te.loc[sample_indices, feat], y_test.loc[sample_indices], 
                   alpha=0.4, color=col, edgecolor='none', s=15, label='Datos de Prueba')
        
        # Calcular los puntos extremos para dibujar la línea de regresión 
        x_axis = np.linspace(X_te[feat].min(), X_te[feat].max(), 100)
        y_axis = w * x_axis + b
        
        # Dibujar la línea de ajuste
        ax.plot(x_axis, y_axis, color='crimson', linewidth=3, 
                label=f'Ajuste: RMSE=${rmse:,.0f}')
        
        ax.set_title(f'Regresión: {feat} vs Precio', fontsize=11, weight='bold')
        ax.set_xlabel(f'{feat} (Escalado Z-Score)')
        ax.set_ylabel('Precio ($)')
        ax.grid(True, alpha=0.2)
        ax.legend(fontsize='small')
        
    plt.suptitle('Evaluación de 6 Modelos de Regresión Lineal', fontsize=14, weight='bold')
    plt.tight_layout()
    plt.show()

fase1_analisis_columnas()

X_train_scaled, X_test_scaled, y_train, y_test = fase2_escalado_y_visualizacion()

fase3_regresiones_relevantes(X_train_scaled, X_test_scaled, y_train, y_test)