import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import plotly.express as px

st.title("KMeans Clustering: A Hands-On Demo")
st.write("Credits: CampusX (https://youtu.be/UPvv9SprgVo?si=m2FthILIpJyBkomb)")
# Upload CSV
uploaded = st.file_uploader("Upload CSV", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)

    # 1. Preview
    st.write("### Dataset Preview")
    st.dataframe(df.head())

    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()

    if len(numeric_cols) < 2:
        st.error("Dataset must contain at least two numeric columns for clustering.")
        st.stop()
    
    st.write("### Select Features for Clustering")
    selected_features = st.multiselect(
        "Choose at least two numeric columns",
        numeric_cols,
        default=numeric_cols[:2]
    )

    if len(selected_features) < 2:
        st.warning("Please select at least two features.")
        st.stop()
    
    # 2. Initial scatter
    if len(selected_features)==2:
        st.write("### Initial Scatter")
        fig1, ax1 = plt.subplots()
        ax1.scatter(df[selected_features[0]],df[selected_features[1]])
        # ax1.set_xlabel(selected_features[0])
        # ax1.set_ylabel(selected_features[1])
        st.pyplot(fig1)
    elif len(selected_features)==3:
        fig = px.scatter_3d(x=df[selected_features[0]],y=df[selected_features[1]],z=df[selected_features[2]])
        st.plotly_chart(fig,key="initial_3d")
    else:
        st.info("Dimensions are too many to plot")

    # 3. Elbow method
    st.write("### Elbow Method")
    wcss = []
    for i in range(1, 11):
        km = KMeans(n_clusters=i)
        km.fit(df[selected_features])
        wcss.append(km.inertia_)

    fig2, ax2 = plt.subplots()
    ax2.plot(range(1, 11), wcss, marker='o')
    st.pyplot(fig2)

    # 4. Choose k
    k = st.slider("Select number of clusters", 2, 10, 3)

    # 5. Clustering
    km = KMeans(n_clusters=k)
    df['cluster'] = km.fit_predict(df[selected_features])

    # 6. Cluster plot
    st.write("### Cluster Plot")
    if len(selected_features)==2:
        fig3, ax3 = plt.subplots()
        x_col, y_col = selected_features[0], selected_features[1]
        for cid in range(k):
            subset = df[df.cluster == cid]
            ax3.scatter(subset[x_col], subset[y_col], label=f"Cluster {cid}")
        ax3.legend()
        st.pyplot(fig3)
    elif len(selected_features)==3:
        colors = px.colors.qualitative.Plotly
        color_map = {str(i): colors[i % len(colors)] for i in range(k)}

        fig3 = px.scatter_3d(
            df,
            x=selected_features[0], y=selected_features[1], z=selected_features[2],
            color='cluster',
            color_discrete_map=color_map
        )
        st.plotly_chart(fig3, key=f'cluster_3d_k{k}')
    else:
        st.info("Dimensions are too many to plot")

    # 7. Clustered data
    st.write("### Clustered Data")
    st.dataframe(df)

else:
    st.info("Upload the CSV to begin.")
