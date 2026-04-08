#  QSAR MLR Streamlit App  
### Advanced Feature Selection, Clustering & Model Building for Drug Discovery

A powerful **Streamlit-based QSAR (Quantitative Structure–Activity Relationship) application** designed for researchers and students to perform **descriptor processing, feature selection, and Multiple Linear Regression (MLR) modeling** with ease.  

This tool is especially useful for **computational drug discovery, cheminformatics, and pharmaceutical research**.

##  Key Features

###  Data Handling
- Upload molecular descriptor datasets (`.csv`)
- Supports both **numeric and non-numeric columns** (e.g., CHEMBL IDs)
- Automatic:
  - Missing value removal  
  - Empty feature removal  

###  Preprocessing
- Min-Max scaling of **numeric descriptors only**
- Non-numeric columns preserved for reference and download

###  Feature Clustering
- Hierarchical clustering using:
  - `average` linkage (recommended)
  - `single` linkage
  - `complete` linkage  
- Adjustable **distance threshold**

### Feature Selection
####  Single Core
- Fast and simple selection

#### Multi Core (Advanced)
- Parallel feature selection using multiple CPU cores  
- Adjustable:
  - Number of cores  
  - Number of runs  

###  Model Building
- Multiple Linear Regression (MLR)
- Automatically generates:
  - MLR Equation  
  - R² Score  

###  Visualization
- Scatter plot of:
  - Actual vs Predicted values  
- Includes ideal fit line  

###  Export Options
- 📥 Download **Results CSV**
  - Selected features  
  - Actual values  
  - Predicted values  
  - ID columns (if present)

-  Download **Plot (PNG)**

---

##  Application Interface

| Section | Description |
|--------|------------|
| Sidebar | Clustering & feature selection settings |
| Main Panel | Dataset preview, results, plots |
| Download Buttons | Export results and plots |


## 
The app built by refering pyqsar (https://github.com/crong-k/pyqsar_tutorial) codes on github and AI used to refine the code for better interface.
