import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import numpy as np

# =========================================================================
# FASE I: PREPROCESAMIENTO DE DATOS
# =========================================================================

# --- 1. Carga de Datos ---
try:
    df = pd.read_excel('ETL-limpio.xlsx')
    print("Datos cargados correctamente.")
except FileNotFoundError:
    print("Error: Asegúrate de que el archivo 'ETL-limpio.xlsx' exista en el directorio.")
    exit()

# Definición de las variables
VARIABLES_A_EXCLUIR = ['precio_limpio', 'nombre_medicamento', 'nombre_medicamento_limpio'] 
COLUMNAS_CATEGORICAS = ['gramaje_unidad', 'gramaje_tipo', 'presentacion_tipo']


# --- 2. Codificación Categórica (One-Hot Encoding) ---
# Se eliminan las columnas de texto y la variable objetivo
df_features = df.drop(columns=VARIABLES_A_EXCLUIR, errors='ignore')

# Se aplica One-Hot Encoding SÓLO a las columnas categóricas
df_codificado = pd.get_dummies(df_features, 
                               columns=COLUMNAS_CATEGORICAS, 
                               drop_first=True) 

X = df_codificado

print(f"\nDimensiones de los datos codificados (muestras, features): {X.shape}")
print("Variables (primeras 5):", list(X.columns[:5]))
print("-" * 40)


# --- 3. Estandarización de Datos (Scaling) ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nDatos Estandarizados (X_scaled) listos para el Clustering.")
print(f"Media de la primera columna estandarizada: {np.mean(X_scaled[:, 0]):.4f}")
print(f"Desviación estándar de la primera columna estandarizada: {np.std(X_scaled[:, 0]):.4f}")

# El DataFrame estandarizado (útil para análisis posteriores)
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)


# =========================================================================
# FASE II: BÚSQUEDA DEL K ÓPTIMO (K-MEANS)
# =========================================================================

# --- 4. Búsqueda del K Óptimo ---
k_range = range(2, 11)
inercia = []
silhouette_scores = []

print("\nIniciando búsqueda del K óptimo...")
for k in k_range:
    # 4.1. Entrenar K-Means con el valor actual de k
    # Se utiliza n_init=10 para asegurar que se prueben 10 inicializaciones distintas
    kmeans_model = KMeans(n_clusters=k, 
                          init='k-means++', 
                          max_iter=300, 
                          n_init=10, 
                          random_state=42)
    kmeans_model.fit(X_scaled)
    
    # 4.2. Recolectar la Inercia (Método del Codo)
    inercia.append(kmeans_model.inertia_)
    
    # 4.3. Recolectar el Silhouette Score (Métrica de calidad)
    if k > 1:
        score = silhouette_score(X_scaled, kmeans_model.labels_)
        silhouette_scores.append(score)
        print(f"k={k}: Silhouette Score = {score:.4f}")

# --- 5. Determinación del K Óptimo (Basado en Score) ---

# Convertimos k_range a lista y excluimos k=1 (que no tiene score)
k_values_for_score = list(k_range)[0:] # k_range = [2, 3, ..., 10]
                                      # NOTA: En este caso no es necesario [1:] porque k_range[0]=2
                                      # y Silhouette Score se calculó desde k=2.

# El rango del Silhouette Score empieza en k=2, que corresponde al índice 0 de la lista silhouette_scores
best_k_index = np.argmax(silhouette_scores) 

# Usamos k_values_for_score para indexar correctamente
best_k = k_values_for_score[best_k_index] 
best_score = silhouette_scores[best_k_index]

# Definición de la variable clave para el siguiente paso
K_OPTIMO = best_k


# --- 6. Visualización de Resultados de Búsqueda (CORREGIDO) ---

# 6.1. Gráfico del Método del Codo
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(k_range, inercia, marker='o')
plt.title('Método del Codo (Elbow Method)')
plt.xlabel('Número de Clústeres (k)')
plt.ylabel('Inercia (Suma de Cuadrados Intra-Clúster)')
plt.grid(True)
# 



# 6.2. Gráfico del Silhouette Score
plt.subplot(1, 2, 2)
# CORRECCIÓN: Usamos el k_range completo (índices 0 a 8 para k=2 a 10) para coincidir con los 9 elementos de silhouette_scores
plt.plot(k_range, silhouette_scores, marker='o', color='green') 
plt.title('Silhouette Score por k')
plt.xlabel('Número de Clústeres (k)')
plt.ylabel('Silhouette Score')
plt.grid(True)
# Línea para indicar el k óptimo
plt.axvline(x=best_k, color='red', linestyle='--', label=f'k Óptimo = {best_k} ({best_score:.2f})')
plt.legend()


plt.tight_layout()
plt.show()


# --- 7. Conclusión de la Fase II ---
print("-" * 40)
print(f"El k que maximiza el Silhouette Score es: {K_OPTIMO} con un Score de {best_score:.4f}")
print("Este valor de k será usado para el modelo K-Means Optimizado en la siguiente etapa.")
print("-" * 40)


from sklearn.cluster import DBSCAN
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score

# =========================================================================
# FASE III: EVALUACIÓN Y OPTIMIZACIÓN DEL MODELO
# =========================================================================

print("\n" + "="*50)
print(f"4. EVALUACIÓN Y OPTIMIZACIÓN (K_OPTIMO={K_OPTIMO})")
print("="*50)

resultados = {}

# --- 4.1. Modelo 1: K-Means Optimizado (k=10) ---

print(f"Entrenando K-Means Optimizado (k={K_OPTIMO})...")
kmeans_optimo = KMeans(n_clusters=K_OPTIMO, init='k-means++', max_iter=300, n_init=10, random_state=42)
kmeans_optimo.fit(X_scaled)

# Cálculo de Métricas
labels_kmeans = kmeans_optimo.labels_
score_silueta_kmeans = silhouette_score(X_scaled, labels_kmeans)
score_ch_kmeans = calinski_harabasz_score(X_scaled, labels_kmeans)
score_db_kmeans = davies_bouldin_score(X_scaled, labels_kmeans)

resultados['K-Means Optimizado'] = {
    'Silhouette Score': score_silueta_kmeans,
    'Calinski-Harabasz Index': score_ch_kmeans,
    'Davies-Bouldin Index': score_db_kmeans,
    'Clústeres': K_OPTIMO,
    'Etiquetas': labels_kmeans
}


# --- 4.2. Modelo 2: DBSCAN (Detección de Densidad) ---
# Nota: Usaremos parámetros iniciales de referencia, ya que la optimización de DBSCAN
# es un proceso de prueba y error.

# Parámetros iniciales: eps=0.5 (radio de vecindad), min_samples=36 (2 * features)
EPS_INICIAL = 0.5
MIN_SAMPLES_INICIAL = X_scaled.shape[1] * 2

print("\nEntrenando DBSCAN (Modelo de Densidad)...")
dbscan_model = DBSCAN(eps=EPS_INICIAL, min_samples=MIN_SAMPLES_INICIAL)
dbscan_model.fit(X_scaled)

labels_dbscan = dbscan_model.labels_
# Contamos solo los clusters reales (etiquetas != -1)
n_clusters_dbscan = len(np.unique(labels_dbscan[labels_dbscan != -1])) 

if n_clusters_dbscan > 1:
    # Filtramos los outliers (-1) para el cálculo de métricas internas
    mask = labels_dbscan != -1
    score_silueta_dbscan = silhouette_score(X_scaled[mask], labels_dbscan[mask])
    score_ch_dbscan = calinski_harabasz_score(X_scaled[mask], labels_dbscan[mask])
    score_db_dbscan = davies_bouldin_score(X_scaled[mask], labels_dbscan[mask])
    
    resultados['DBSCAN (Inicial)'] = {
        'Silhouette Score': score_silueta_dbscan,
        'Calinski-Harabasz Index': score_ch_dbscan,
        'Davies-Bouldin Index': score_db_dbscan,
        'Clústeres': n_clusters_dbscan,
        'Etiquetas': labels_dbscan
    }
else:
    # Si DBSCAN solo encontró 0 o 1 clúster (el resto es ruido), no se pueden calcular las métricas
    resultados['DBSCAN (Inicial)'] = {
        'Silhouette Score': 'N/A (Menos de 2 clústeres)',
        'Calinski-Harabasz Index': 'N/A',
        'Davies-Bouldin Index': 'N/A',
        'Clústeres': n_clusters_dbscan,
        'Etiquetas': labels_dbscan
    }
    print(f"DBSCAN falló: Solo encontró {n_clusters_dbscan} clústeres. La mayoría son ruido.")


# --- 4.3. Comparación de Resultados ---

print("\n" + "="*50)
print("TABLA DE COMPARACIÓN Y EVALUACIÓN FINAL")
print("="*50)

# Formato de tabla para la terminal
print(f"{'Modelo':<25} | {'Clústeres':<10} | {'Silhouette Score':<18} | {'CH Index (Alto=Mejor)':<25} | {'DB Index (Bajo=Mejor)':<25}")
print("-" * 115)
for nombre, metricas in resultados.items():
    s_score = f"{metricas['Silhouette Score']:.4f}" if isinstance(metricas['Silhouette Score'], float) else metricas['Silhouette Score']
    ch_score = f"{metricas['Calinski-Harabasz Index']:.2f}" if isinstance(metricas['Calinski-Harabasz Index'], float) else metricas['Calinski-Harabasz Index']
    db_score = f"{metricas['Davies-Bouldin Index']:.4f}" if isinstance(metricas['Davies-Bouldin Index'], float) else metricas['Davies-Bouldin Index']
    
    print(f"{nombre:<25} | {metricas['Clústeres']:<10} | {s_score:<18} | {ch_score:<25} | {db_score:<25}")

# =========================================================================
# SIGUIENTE FASE: VISUALIZACIÓN DE RESULTADOS Y CONCLUSIONES
# =========================================================================

from sklearn.decomposition import PCA
import seaborn as sns

# =========================================================================
# FASE IV: VISUALIZACIÓN DE RESULTADOS
# =========================================================================

# --- 5.1. Reducción de Dimensionalidad con PCA (2 Componentes) ---
print("\n" + "="*50)
print("5. VISUALIZACIÓN (PCA)")
print("="*50)

pca = PCA(n_components=2)
# Aplicamos PCA a los datos estandarizados
X_pca = pca.fit_transform(X_scaled)

# Creamos un DataFrame para la visualización
pca_df = pd.DataFrame(data=X_pca, 
                      columns=['Componente Principal 1', 'Componente Principal 2'])

# Añadimos las etiquetas de clúster del modelo K-Means óptimo
pca_df['Cluster'] = kmeans_optimo.labels_
pca_df['Cluster'] = pca_df['Cluster'].astype('category')
pca_df['Precio_Limpio'] = df['precio_limpio'] # Añadimos el precio original para análisis

# --- 5.2. Gráfica de Dispersión de Clústeres (PCA) ---
plt.figure(figsize=(10, 8))
sns.scatterplot(x='Componente Principal 1', 
                y='Componente Principal 2', 
                hue='Cluster', 
                palette=sns.color_palette("hsv", n_colors=K_OPTIMO),
                data=pca_df, 
                legend='full', 
                alpha=0.7)

plt.title(f'Segmentación de Medicamentos (K-Means K={K_OPTIMO}) proyectada por PCA')
plt.xlabel(f'Componente Principal 1 ({pca.explained_variance_ratio_[0]*100:.2f}% de Varianza)')
plt.ylabel(f'Componente Principal 2 ({pca.explained_variance_ratio_[1]*100:.2f}% de Varianza)')
plt.grid(True)
plt.show()

# --- 5.3. Análisis del Precio por Clúster ---

# Agrupamos y calculamos las estadísticas clave del precio por clúster
analisis_precio = pca_df.groupby('Cluster')['Precio_Limpio'].agg(['count', 'mean', 'min', 'max']).reset_index()
analisis_precio.rename(columns={'count': 'Tamaño', 'mean': 'Precio Promedio', 'min': 'Precio Mínimo', 'max': 'Precio Máximo'}, inplace=True)

print("\nAnálisis de Precio por Clúster:")
print(analisis_precio.to_markdown(index=False, floatfmt=".2f"))

# =========================================================================
# CONCLUSIÓN FINAL
# =========================================================================