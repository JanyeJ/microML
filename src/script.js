// MicroML - Enhanced Machine Learning in the Browser
const trainBtn = document.getElementById('trainBtn');
const predictBtn = document.getElementById('predictBtn');
const trainCustomBtn = document.getElementById('trainCustomBtn');
const saveBtn = document.getElementById('saveBtn');
const loadBtn = document.getElementById('loadBtn');
const customPredictBtn = document.getElementById('customPredictBtn');
const output = document.getElementById('output');
const dataInput = document.getElementById('dataInput');
const customInput = document.getElementById('customInput');

let model;
let lossChart;

// Settings and UI Enhancement Variables
const settingsBtn = document.getElementById('settingsBtn');
const settingsModal = document.getElementById('settingsModal');
const closeSettings = document.getElementById('closeSettings');
const applySettings = document.getElementById('applySettings');
const resetSettings = document.getElementById('resetSettings');
const darkModeToggle = document.getElementById('darkModeToggle');
const liveInput = document.getElementById('liveInput');
const liveResult = document.getElementById('liveResult');
const equationDisplay = document.getElementById('equationDisplay');

// Settings values
let modelSettings = {
  modelType: 'nn',
  epochs: 200,
  learningRate: 0.01,
  hiddenNeurons: 10,
  activation: 'relu',
  validationSplit: 0.2
};

// Initialize loss chart
function initChart() {
  const ctx = document.getElementById('lossChart').getContext('2d');
  lossChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: [],
      datasets: [{
        label: 'Loss',
        data: [],
        borderColor: 'rgba(102, 126, 234, 1)',
        backgroundColor: 'rgba(102, 126, 234, 0.1)',
        borderWidth: 2,
        fill: true,
        tension: 0.4
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          beginAtZero: true,
          grid: {
            color: 'rgba(0, 0, 0, 0.1)'
          }
        },
        x: {
          grid: {
            color: 'rgba(0, 0, 0, 0.1)'
          }
        }
      },
      plugins: {
        legend: {
          display: true,
          position: 'top'
        },
        title: {
          display: true,
          text: 'Training Loss Over Time'
        }
      },
      animation: {
        duration: 0 // Disable animations for real-time updates
      }
    }
  });
}

// Accuracy (R²) chart
let accuracyChart;
function initAccuracyChart() {
  const accuracyCtx = document.getElementById('accuracyChart').getContext('2d');
  accuracyChart = new Chart(accuracyCtx, {
    type: 'line',
    data: {
      labels: [],
      datasets: [{
        label: 'R² Score',
        data: [],
        borderColor: 'rgba(54, 162, 235, 1)',
        backgroundColor: 'rgba(54, 162, 235, 0.2)',
        fill: true,
        tension: 0.1,
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { y: { min: 0, max: 1 } },
      animation: false,
      plugins: {
        title: {
          display: true,
          text: 'R² Score Over Time'
        }
      }
    }
  });
}

// Prediction visualization chart
let predictionChart;
function initPredictionChart() {
  const predictionCtx = document.getElementById('predictionChart').getContext('2d');
  predictionChart = new Chart(predictionCtx, {
    type: 'scatter',
    data: {
      datasets: [
        {
          label: 'Training Data',
          data: [],
          backgroundColor: 'rgba(255, 99, 132, 1)'
        },
        {
          label: 'Model Predictions',
          data: [],
          backgroundColor: 'rgba(54, 162, 235, 1)'
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { type: 'linear', position: 'bottom' }
      },
      plugins: {
        title: {
          display: true,
          text: 'Model Predictions vs Training Data'
        }
      }
    }
  });
}

// Utility: R² score for regression
function r2Score(yTrue, yPred) {
  const mean = yTrue.reduce((a, b) => a + b, 0) / yTrue.length;
  let ssTot = 0, ssRes = 0;
  for (let i = 0; i < yTrue.length; i++) {
    ssTot += Math.pow(yTrue[i] - mean, 2);
    ssRes += Math.pow(yTrue[i] - yPred[i], 2);
  }
  return 1 - (ssRes / ssTot);
}

// Create a model based on settings
function createModel() {
  model = tf.sequential();

  switch (modelSettings.modelType) {
    case 'linear':
      model.add(tf.layers.dense({ units: 1, inputShape: [1] }));
      break;
    
    case 'poly':
      model.add(tf.layers.dense({ units: 5, activation: 'relu', inputShape: [1] }));
      model.add(tf.layers.dense({ units: 1 }));
      break;
    
    case 'nn':
    default:
      model.add(tf.layers.dense({ 
        units: modelSettings.hiddenNeurons, 
        activation: modelSettings.activation, 
        inputShape: [1] 
      }));
      model.add(tf.layers.dense({ 
        units: modelSettings.hiddenNeurons, 
        activation: modelSettings.activation 
      }));
      model.add(tf.layers.dense({ units: 1 }));
      break;
  }

  model.compile({
    optimizer: tf.train.adam(modelSettings.learningRate),
    loss: 'meanSquaredError'
  });

  output.textContent = `✅ ${modelSettings.modelType.toUpperCase()} model created successfully!`;
  equationDisplay.textContent = 'Train the model to see the learned equation';
}

// Clear the chart
function clearChart() {
  if (lossChart) {
    lossChart.data.labels = [];
    lossChart.data.datasets[0].data = [];
    lossChart.update();
  }
}

// Enhanced training function that accepts tensors
// Patch trainModel to use onEpochUpdate and onTrainingEnd
async function trainModel(xsTensor, ysTensor, description = 'model') {
  if (!model) createModel();
  clearChart();
  if (accuracyChart) {
    accuracyChart.data.labels = [];
    accuracyChart.data.datasets[0].data = [];
    accuracyChart.update();
  }
  resetProgressBar();
  output.classList.add('loading');
  output.textContent = `Training ${description}...`;
  setButtonsEnabled(false);
  try {
    await model.fit(xsTensor, ysTensor, {
      epochs: modelSettings.epochs,
      validationSplit: modelSettings.validationSplit,
      callbacks: {
        onEpochEnd: async (epoch, logs) => {
          // Update loss chart
          if (lossChart && epoch % 5 === 0) {
            lossChart.data.labels.push(epoch + 1);
            lossChart.data.datasets[0].data.push(logs.loss);
            lossChart.update('none');
          }
          // Calculate and update R² (accuracy) every 5 epochs
          if (accuracyChart && epoch % 5 === 0) {
            const xsArr = await xsTensor.array();
            const ysArr = await ysTensor.array();
            const preds = await model.predict(xsTensor).array();
            const yTrue = ysArr.flat();
            const yPred = preds.flat();
            const r2 = r2Score(yTrue, yPred);
            accuracyChart.data.labels.push(epoch + 1);
            accuracyChart.data.datasets[0].data.push(r2);
            accuracyChart.update('none');
          }
          // Update output every 10 epochs
          if (epoch % 10 === 0) {
            output.textContent = `Training ${description}... Epoch ${epoch + 1}/200, Loss: ${logs.loss.toFixed(6)}`;
          }
          // Update progress bar
          updateProgressBar(epoch, modelSettings.epochs);
          onEpochUpdate(epoch, modelSettings.epochs);
        }
      }
    });
    
    output.textContent = `✅ Training Complete! Final loss: ${lossChart.data.datasets[0].data.slice(-1)[0]?.toFixed(6) || 'N/A'}`;
    // Show final R²
    if (accuracyChart) {
      const xsArr = await xsTensor.array();
      const ysArr = await ysTensor.array();
      const preds = await model.predict(xsTensor).array();
      const yTrue = ysArr.flat();
      const yPred = preds.flat();
      const r2 = r2Score(yTrue, yPred);
      accuracyChart.data.labels.push('Final');
      accuracyChart.data.datasets[0].data.push(r2);
      accuracyChart.update();
      output.textContent += `, R² = ${(r2 * 100).toFixed(2)}%`;
    }
    // Update prediction chart
    if (typeof updatePredictionChart === 'function') {
      const xsArr = await xsTensor.array();
      const ysArr = await ysTensor.array();
      updatePredictionChart(xsArr.flat(), ysArr.flat());
    }
    // Update weights chart
    updateWeightsChart();
    // Display learned equation after training
    displayLearnedEquation();
  } catch (error) {
    output.textContent = `❌ Training failed: ${error.message}`;
  } finally {
    output.classList.remove('loading');
    setButtonsEnabled(true);
  }
}

// Train model on sample data (y = 2x - 1)
async function trainSampleModel() {
  const xs = tf.tensor2d([1, 2, 3, 4, 5, 6, 7, 8], [8, 1]);
  const ys = tf.tensor2d([1, 3, 5, 7, 9, 11, 13, 15], [8, 1]);
  
  await trainModel(xs, ys, 'sample data (y = 2x - 1)');
  
  // Clean up tensors
  xs.dispose();
  ys.dispose();
}

// Train on custom user data
async function trainCustomModel() {
  const rawData = dataInput.value.trim();
  if (!rawData) {
    output.textContent = '⚠️ Please enter training data first!';
    return;
  }

  // Parse input to arrays
  const xs = [];
  const ys = [];
  const lines = rawData.split('\n').filter(line => line.trim());
  
  for (const line of lines) {
    const parts = line.split(',').map(s => s.trim());
    if (parts.length >= 2) {
      const x = parseFloat(parts[0]);
      const y = parseFloat(parts[1]);
      if (!isNaN(x) && !isNaN(y)) {
        xs.push(x);
        ys.push(y);
      }
    }
  }

  if (xs.length === 0) {
    output.textContent = '❌ Invalid data format! Use: x,y pairs, one per line';
    return;
  }

  if (xs.length < 3) {
    output.textContent = '⚠️ Need at least 3 data points for training';
    return;
  }

  // Create tensors and train model
  const xsTensor = tf.tensor2d(xs, [xs.length, 1]);
  const ysTensor = tf.tensor2d(ys, [ys.length, 1]);

  await trainModel(xsTensor, ysTensor, `custom data (${xs.length} points)`);
  
  // Clean up tensors
  xsTensor.dispose();
  ysTensor.dispose();
}

// Make a prediction
function predict(inputValue = 5) {
  if (!model) {
    output.textContent = '⚠️ Please train the model first!';
    return;
  }
  
  const input = tf.tensor2d([inputValue], [1, 1]);
  const result = model.predict(input);
  
  result.array().then(arr => {
    const prediction = arr[0][0];
    output.textContent = `🎯 Prediction for x=${inputValue}: ${prediction.toFixed(4)}`;
  });
  
  // Clean up tensors
  input.dispose();
  result.dispose();
}

// Custom prediction
function customPredict() {
  const inputValue = parseFloat(customInput.value);
  if (isNaN(inputValue)) {
    output.textContent = '⚠️ Please enter a valid number for prediction';
    return;
  }
  predict(inputValue);
}

// Save model to browser storage
async function saveModel() {
  if (!model) {
    output.textContent = '⚠️ No model to save! Train a model first.';
    return;
  }
  
  try {
    output.textContent = '💾 Saving model...';
    await model.save('indexeddb://microml-model');
    output.textContent = '✅ Model saved successfully to browser storage!';
  } catch (error) {
    output.textContent = `❌ Failed to save model: ${error.message}`;
  }
}

// Load model from browser storage
async function loadModel() {
  try {
    output.textContent = '📂 Loading model...';
    model = await tf.loadLayersModel('indexeddb://microml-model');
    // After loading, compile the model for training/prediction
    model.compile({
      optimizer: tf.train.adam(),
      loss: 'meanSquaredError'
    });
    output.textContent = '✅ Model loaded successfully from browser storage!';
  } catch (error) {
    output.textContent = '❌ No saved model found or failed to load!';
  }
}

// Tab functionality
function initTabs() {
  const tabBtns = document.querySelectorAll('.tab-btn');
  const tabContents = document.querySelectorAll('.tab-content');
  
  tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      // Remove active class from all tabs and content
      tabBtns.forEach(b => b.classList.remove('active'));
      tabContents.forEach(c => c.classList.remove('active'));
      
      // Add active class to clicked tab and corresponding content
      btn.classList.add('active');
      const tabId = btn.getAttribute('data-tab') + '-tab';
      document.getElementById(tabId).classList.add('active');
    });
  });
}

// Utility function to enable/disable buttons
function setButtonsEnabled(enabled) {
  const buttons = [trainBtn, predictBtn, trainCustomBtn, saveBtn, loadBtn, customPredictBtn];
  buttons.forEach(btn => {
    btn.disabled = !enabled;
  });
}

// Update prediction chart after training
async function updatePredictionChart(xsArray, ysArray) {
  if (!predictionChart) return;
  
  predictionChart.data.datasets[0].data = [];
  predictionChart.data.datasets[1].data = [];
  
  // Add actual training points
  for (let i = 0; i < xsArray.length; i++) {
    predictionChart.data.datasets[0].data.push({ x: xsArray[i], y: ysArray[i] });
  }
  
  // Generate prediction curve (50 points)
  const minX = Math.min(...xsArray);
  const maxX = Math.max(...xsArray);
  const step = (maxX - minX) / 50;
  
  for (let x = minX; x <= maxX; x += step) {
    const inputTensor = tf.tensor2d([x], [1, 1]);
    const predTensor = model.predict(inputTensor);
    const predValue = (await predTensor.array())[0][0];
    predictionChart.data.datasets[1].data.push({ x, y: predValue });
    inputTensor.dispose();
    predTensor.dispose();
  }
  
  predictionChart.update();
}

// Settings Modal Functions
function openSettingsModal() {
  settingsModal.style.display = 'block';
  updateSettingsUI();
}

function closeSettingsModal() {
  settingsModal.style.display = 'none';
}

function updateSettingsUI() {
  document.getElementById('modelType').value = modelSettings.modelType;
  document.getElementById('epochs').value = modelSettings.epochs;
  document.getElementById('learningRate').value = modelSettings.learningRate;
  document.getElementById('hiddenNeurons').value = modelSettings.hiddenNeurons;
  document.getElementById('activation').value = modelSettings.activation;
  document.getElementById('validationSplit').value = modelSettings.validationSplit;
  
  // Update value displays
  document.getElementById('epochsValue').textContent = modelSettings.epochs;
  document.getElementById('lrValue').textContent = modelSettings.learningRate;
  document.getElementById('neuronsValue').textContent = modelSettings.hiddenNeurons;
  document.getElementById('valSplitValue').textContent = modelSettings.validationSplit;
}

function applySettingsFromUI() {
  modelSettings.modelType = document.getElementById('modelType').value;
  modelSettings.epochs = parseInt(document.getElementById('epochs').value);
  modelSettings.learningRate = parseFloat(document.getElementById('learningRate').value);
  modelSettings.hiddenNeurons = parseInt(document.getElementById('hiddenNeurons').value);
  modelSettings.activation = document.getElementById('activation').value;
  modelSettings.validationSplit = parseFloat(document.getElementById('validationSplit').value);
  
  // Recreate model with new settings
  model = null;
  output.textContent = '✅ Settings applied! Model will be recreated on next training.';
  closeSettingsModal();
}

function resetSettingsToDefaults() {
  modelSettings = {
    modelType: 'nn',
    epochs: 200,
    learningRate: 0.01,
    hiddenNeurons: 10,
    activation: 'relu',
    validationSplit: 0.2
  };
  updateSettingsUI();
}

// Dark Mode Functions
function toggleDarkMode() {
  document.body.classList.toggle('dark-mode');
  localStorage.setItem('darkMode', document.body.classList.contains('dark-mode'));
}

function loadDarkModePreference() {
  const isDarkMode = localStorage.getItem('darkMode') === 'true';
  if (isDarkMode) {
    document.body.classList.add('dark-mode');
    darkModeToggle.checked = true;
  }
}

// Live Prediction Function
function updateLivePrediction() {
  const inputValue = parseFloat(liveInput.value);
  if (isNaN(inputValue) || !model) {
    liveResult.textContent = '-';
    return;
  }
  
  const input = tf.tensor2d([inputValue], [1, 1]);
  const result = model.predict(input);
  
  result.array().then(arr => {
    const prediction = arr[0][0];
    liveResult.textContent = prediction.toFixed(3);
    liveResult.classList.add('updated');
    setTimeout(() => liveResult.classList.remove('updated'), 500);
  });
  
  input.dispose();
  result.dispose();
}

// Display Learned Equation
function displayLearnedEquation() {
  if (!model) return;
  
  try {
    const weights = model.getWeights();
    if (weights.length >= 2) {
      const w = weights[0].dataSync();
      const b = weights[1].dataSync();
      
      if (modelSettings.modelType === 'linear') {
        equationDisplay.textContent = `y = ${w[0].toFixed(3)}x + ${b[0].toFixed(3)}`;
      } else {
        equationDisplay.textContent = `Neural Network with ${modelSettings.hiddenNeurons} neurons`;
      }
    }
  } catch (error) {
    equationDisplay.textContent = 'Equation extraction not available for this model';
  }
}

// === THEME SELECTOR ===
const themeSelector = document.getElementById('themeSelector');
const themeMap = {
  light: '',
  dark: 'dark-mode',
  neon: 'neon-theme',
  pastel: 'pastel-theme'
};
themeSelector.addEventListener('change', () => {
  Object.values(themeMap).forEach(cls => cls && document.body.classList.remove(cls));
  const selected = themeSelector.value;
  if (themeMap[selected]) document.body.classList.add(themeMap[selected]);
  localStorage.setItem('mlTheme', selected);
});
// Load theme on startup
(function(){
  const saved = localStorage.getItem('mlTheme');
  if (saved && themeMap[saved]) {
    themeSelector.value = saved;
    document.body.classList.add(themeMap[saved]);
  }
})();

// === MODEL COMPARISON ===
const compareMode = document.getElementById('compareMode');
let isCompare = false;
compareMode.addEventListener('change', () => {
  isCompare = compareMode.checked;
  output.textContent = isCompare ? 'Model comparison enabled!' : 'Model comparison off.';
});

// === NOISE INJECTION ===
const injectNoiseBtn = document.getElementById('injectNoiseBtn');
let noiseInjected = false;
injectNoiseBtn.addEventListener('click', () => {
  noiseInjected = !noiseInjected;
  injectNoiseBtn.classList.toggle('active', noiseInjected);
  injectNoiseBtn.textContent = noiseInjected ? 'Noise: ON' : 'Inject Noise';
  output.textContent = noiseInjected ? 'Noise will be added to training data.' : 'Noise off.';
});

// === DATA SPLIT SLIDER ===
const dataSplit = document.getElementById('dataSplit');
const splitValue = document.getElementById('splitValue');
let trainSplit = 0.8;
dataSplit.addEventListener('input', (e) => {
  trainSplit = parseFloat(e.target.value);
  splitValue.textContent = `${Math.round(trainSplit*100)}/${Math.round((1-trainSplit)*100)}`;
});

// === EXPORT CHART AS PNG ===
document.getElementById('exportPNG').addEventListener('click', () => {
  const chart = document.getElementById('predictionChart');
  const url = chart.toDataURL('image/png');
  const a = document.createElement('a');
  a.href = url;
  a.download = 'microml_chart.png';
  a.click();
});

// === EXPORT MODEL ===
document.getElementById('exportModel').addEventListener('click', async () => {
  if (!model) return alert('Train a model first!');
  await model.save('downloads://microml-model');
  output.textContent = 'Model exported as .json and .bin!';
});

// === TRAINING PROGRESS BAR ===
const progressBar = document.getElementById('progressBar');
const progressFill = document.getElementById('progressFill');
function updateProgressBar(epoch, total) {
  progressFill.style.width = `${(epoch/total)*100}%`;
}
function resetProgressBar() {
  progressFill.style.width = '0%';
}

// === LIVE WEIGHTS BAR CHART ===
let weightsChart;
function initWeightsChart() {
  const ctx = document.getElementById('weightsChart').getContext('2d');
  weightsChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: [],
      datasets: [{
        label: 'Weights',
        data: [],
        backgroundColor: 'rgba(255, 206, 86, 0.7)'
      }]
    },
    options: {
      responsive: false,
      animation: false,
      scales: { y: { beginAtZero: true } }
    }
  });
}
function updateWeightsChart() {
  if (!model || !weightsChart) return;
  try {
    const w = model.getWeights()[0].dataSync();
    weightsChart.data.labels = Array.from({length: w.length}, (_,i)=>`w${i+1}`);
    weightsChart.data.datasets[0].data = Array.from(w);
    weightsChart.update();
  } catch {}
}

// Call this after training each epoch
function onEpochUpdate(epoch, totalEpochs) {
  updateProgressBar(epoch+1, totalEpochs);
  updateWeightsChart();
}

// Call this after training ends
function onTrainingEnd() {
  resetProgressBar();
  updateWeightsChart();
}

// Event listeners
trainBtn.addEventListener('click', trainSampleModel);

predictBtn.addEventListener('click', () => predict(5));

trainCustomBtn.addEventListener('click', trainCustomModel);

saveBtn.addEventListener('click', saveModel);

loadBtn.addEventListener('click', loadModel);

customPredictBtn.addEventListener('click', customPredict);

// Allow Enter key in custom input
customInput.addEventListener('keypress', (e) => {
  if (e.key === 'Enter') {
    customPredict();
  }
});

// Initialize chart and tabs when page loads
document.addEventListener('DOMContentLoaded', () => {
  initChart();
  initAccuracyChart();
  initPredictionChart();
  initWeightsChart();
  initTabs();
  loadDarkModePreference();
  updateSettingsUI();
  output.textContent = '🚀 MicroML ready! Train a model to get started.';
});

// Clean up TensorFlow.js resources when page unloads
window.addEventListener('beforeunload', () => {
  if (model) {
    model.dispose();
  }
});

// Settings modal functionality
settingsBtn.addEventListener('click', () => {
  settingsModal.classList.add('active');
});

closeSettings.addEventListener('click', () => {
  settingsModal.classList.remove('active');
});

applySettings.addEventListener('click', () => {
  // Get values from settings form
  const epochs = parseInt(document.getElementById('epochsInput').value);
  const learningRate = parseFloat(document.getElementById('learningRateInput').value);
  const hiddenNeurons = parseInt(document.getElementById('hiddenNeuronsInput').value);
  const activation = document.getElementById('activationSelect').value;
  const validationSplit = parseFloat(document.getElementById('validationSplitInput').value);
  
  // Validate and apply settings
  if (epochs > 0) modelSettings.epochs = epochs;
  if (learningRate > 0) modelSettings.learningRate = learningRate;
  if (hiddenNeurons > 0) modelSettings.hiddenNeurons = hiddenNeurons;
  modelSettings.activation = activation;
  if (validationSplit > 0 && validationSplit < 1) modelSettings.validationSplit = validationSplit;
  
  output.textContent = '✅ Settings applied!';

  // Close modal
  settingsModal.classList.remove('active');
});

// Reset settings to default values
resetSettings.addEventListener('click', () => {
  modelSettings = {
    modelType: 'nn',
    epochs: 200,
    learningRate: 0.01,
    hiddenNeurons: 10,
    activation: 'relu',
    validationSplit: 0.2
  };
  output.textContent = '⚙️ Settings reset to default values.';
});

// Dark mode toggle
darkModeToggle.addEventListener('change', (e) => {
  if (e.target.checked) {
    document.body.classList.add('dark-mode');
    output.textContent = '🌙 Dark mode enabled';
  } else {
    document.body.classList.remove('dark-mode');
    output.textContent = '☀️ Light mode enabled';
  }
});

// Live input feature
liveInput.addEventListener('input', (e) => {
  const inputValue = e.target.value;
  if (!inputValue) {
    liveResult.textContent = '';
    equationDisplay.textContent = '';
    return;
  }
  
  // Simple parsing for live preview (assuming valid input)
  const parsedValue = parseFloat(inputValue);
  if (!isNaN(parsedValue)) {
    // Update live result (prediction)
    const inputTensor = tf.tensor2d([parsedValue], [1, 1]);
    const predTensor = model.predict(inputTensor);
    const predValue = predTensor.dataSync()[0];
    liveResult.textContent = `Prediction: ${predValue.toFixed(4)}`;
    
    // Update equation display (for linear models)
    equationDisplay.textContent = `y = ${model.layers[0].weights[0].dataSync()[0].toFixed(4)}x + ${model.layers[2].weights[0].dataSync()[0].toFixed(4)}`;
    
    inputTensor.dispose();
    predTensor.dispose();
  } else {
    liveResult.textContent = 'Invalid input';
    equationDisplay.textContent = '';
  }
});

// Settings Modal Event Listeners
settingsBtn.addEventListener('click', openSettingsModal);
closeSettings.addEventListener('click', closeSettingsModal);
applySettings.addEventListener('click', applySettingsFromUI);
resetSettings.addEventListener('click', resetSettingsToDefaults);

// Dark Mode Toggle
darkModeToggle.addEventListener('change', toggleDarkMode);

// Live Prediction Input
liveInput.addEventListener('input', updateLivePrediction);
liveInput.addEventListener('keypress', (e) => {
  if (e.key === 'Enter') {
    updateLivePrediction();
  }
});

// Settings Sliders Real-time Updates
document.getElementById('epochs').addEventListener('input', (e) => {
  document.getElementById('epochsValue').textContent = e.target.value;
});

document.getElementById('learningRate').addEventListener('input', (e) => {
  document.getElementById('lrValue').textContent = e.target.value;
});

document.getElementById('hiddenNeurons').addEventListener('input', (e) => {
  document.getElementById('neuronsValue').textContent = e.target.value;
});

document.getElementById('validationSplit').addEventListener('input', (e) => {
  document.getElementById('valSplitValue').textContent = e.target.value;
});

// Close modal when clicking outside
window.addEventListener('click', (e) => {
  if (e.target === settingsModal) {
    closeSettingsModal();
  }
});
