# 🤖 MicroML: Tiny Machine Learning in the Browser

A lightweight, interactive machine learning playground that runs entirely in your browser using TensorFlow.js!

## ✨ Features

- **🚀 Quick Start**: Train a sample linear regression model with one click
- **📊 Custom Data Training**: Input your own x,y data pairs for training
- **💾 Model Persistence**: Save and load models to/from browser storage
- **📈 Real-time Visualization**: Watch training progress with live loss charts
- **🎯 Interactive Predictions**: Make predictions with custom input values
- **📱 Responsive Design**: Beautiful, modern UI that works on all devices

## 🚀 Getting Started

### Option 1: Use Live Server (Recommended)
1. Install the **Live Server** extension in VS Code
2. Right-click on `src/index.html` and select "Open with Live Server"
3. Your browser will open with the MicroML interface

### Option 2: Python HTTP Server
1. Open terminal in the `microml/` directory
2. Run: `python3 -m http.server 8000`
3. Open your browser to `http://localhost:8000/src/`

### Option 3: Direct File Access
Simply open `src/index.html` in your browser (some features may be limited due to CORS)

## 🎯 How to Use

### 1. Quick Training
- Click **"Train Sample Model"** to train on sample data (y = 2x - 1)
- Watch the loss decrease in real-time on the chart
- Click **"Predict (x=5)"** to see the model's prediction

### 2. Custom Data Training
- Enter your own data in the textarea (format: `x,y` pairs, one per line)
- Example data:
  ```
  1,2
  2,4
  3,6
  4,8
  ```
- Click **"Train on Custom Data"**
- Monitor training progress on the loss chart

### 3. Model Management
- **Save Model**: Stores your trained model in browser storage
- **Load Model**: Retrieves a previously saved model
- Models persist between browser sessions!

### 4. Custom Predictions
- Enter any x value in the input field
- Click **"Predict"** to see what the model thinks y should be
- Press Enter in the input field for quick predictions

## 🛠️ Technical Details

- **Frontend**: Vanilla HTML, CSS, JavaScript
- **ML Library**: TensorFlow.js 4.8.0
- **Visualization**: Chart.js
- **Model**: Simple linear regression (1 input → 1 output)
- **Storage**: IndexedDB via TensorFlow.js model saving

## 📁 Project Structure

```
microml/
├── public/          # Static assets (empty for now)
├── src/
│   ├── index.html   # Main HTML file
│   ├── style.css    # Modern CSS styling
│   └── script.js    # Enhanced ML functionality
└── README.md        # This file
```

## 🎨 Features Explained

### Real-time Training Visualization
- Loss chart updates every 5 epochs during training
- Smooth animations and modern chart styling
- Shows training progress and final convergence

### Smart Data Parsing
- Automatically handles various input formats
- Validates data before training
- Provides helpful error messages

### Memory Management
- Proper tensor disposal to prevent memory leaks
- Automatic cleanup on page unload
- Efficient real-time chart updates

### User Experience
- Loading animations during training
- Button states and validation
- Responsive design for mobile devices
- Keyboard shortcuts (Enter to predict)

## 🚀 Next Steps

Want to extend MicroML further? Consider adding:

- **Multi-variable regression**: Support for multiple input features
- **Different model types**: Neural networks, polynomial regression
- **Data preprocessing**: Normalization, scaling, outlier detection
- **Model comparison**: Train multiple models and compare performance
- **Export functionality**: Download trained models or predictions
- **Data visualization**: Plot input data and model predictions
- **Advanced optimizers**: Adam, RMSprop, etc.

## 🤝 Contributing

This is a learning project! Feel free to:
- Add new features
- Improve the UI/UX
- Optimize performance
- Add more ML algorithms
- Create better documentation

## 📝 License

Free to use for learning and experimentation!

---

**Happy Learning!** 🎓✨
