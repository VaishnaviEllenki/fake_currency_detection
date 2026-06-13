document.addEventListener('DOMContentLoaded', () => {
    // Elements
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const uploadForm = document.getElementById('uploadForm');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const previewContainer = document.getElementById('previewContainer');
    const imagePreview = document.getElementById('imagePreview');
    const removeBtn = document.getElementById('removeBtn');
    
    const loader = document.getElementById('loader');
    const emptyState = document.getElementById('emptyState');
    const resultContent = document.getElementById('resultContent');
    
    // Result Elements
    const resultBadge = document.getElementById('resultBadge');
    const confidenceValue = document.getElementById('confidenceValue');
    const confidenceFill = document.getElementById('confidenceFill');
    const visGray = document.getElementById('visGray');
    const visEdge = document.getElementById('visEdge');
    const visEnhance = document.getElementById('visEnhance');

    let currentFile = null;

    if (dropZone) {
        // Drag and Drop Handlers
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, preventDefaults, false);
        });

        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }

        ['dragenter', 'dragover'].forEach(eventName => {
            dropZone.addEventListener(eventName, () => {
                dropZone.classList.add('dragover');
            }, false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, () => {
                dropZone.classList.remove('dragover');
            }, false);
        });

        dropZone.addEventListener('drop', handleDrop, false);
        dropZone.addEventListener('click', () => fileInput.click());
        fileInput.addEventListener('change', handleFiles);
        removeBtn.addEventListener('click', resetUpload);
        uploadForm.addEventListener('submit', handleSubmit);
    }

    function handleDrop(e) {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            fileInput.files = files; // Assign to input
            handleFiles({ target: fileInput });
        }
    }

    function handleFiles(e) {
        const file = e.target.files[0];
        if (file && file.type.startsWith('image/')) {
            currentFile = file;
            
            // Show preview
            const reader = new FileReader();
            reader.onload = (e) => {
                imagePreview.src = e.target.result;
                dropZone.style.display = 'none';
                previewContainer.style.display = 'block';
                analyzeBtn.disabled = false;
            }
            reader.readAsDataURL(file);
        } else {
            alert('Please upload a valid image file.');
            resetUpload();
        }
    }

    function resetUpload() {
        currentFile = null;
        fileInput.value = '';
        dropZone.style.display = 'block';
        previewContainer.style.display = 'none';
        imagePreview.src = '';
        analyzeBtn.disabled = true;
        
        // Reset results area
        resultContent.style.display = 'none';
        emptyState.style.display = 'flex';
    }

    async function handleSubmit(e) {
        e.preventDefault();
        if (!currentFile) return;

        const formData = new FormData();
        formData.append('file', currentFile);

        // UI Changes for Loading
        analyzeBtn.disabled = true;
        analyzeBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Processing...';
        emptyState.style.display = 'none';
        resultContent.style.display = 'none';
        loader.style.display = 'block';

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (response.ok) {
                displayResults(data);
            } else {
                alert('Error: ' + data.error);
                resetUpload();
            }
        } catch (error) {
            console.error('Error:', error);
            alert('An error occurred during analysis.');
            resetUpload();
        } finally {
            // Restore button
            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = '<i class="fa-solid fa-microchip"></i> Analyze Note';
            loader.style.display = 'none';
        }
    }

    function displayResults(data) {
        resultContent.style.display = 'block';
        
        // Setup Badge
        if (data.prediction === 'Genuine') {
            resultBadge.className = 'badge badge-lg badge-success';
            resultBadge.innerHTML = '<i class="fa-solid fa-check-circle"></i> Genuine Note';
            confidenceFill.className = 'progress-fill fill-success';
        } else {
            resultBadge.className = 'badge badge-lg badge-danger';
            resultBadge.innerHTML = '<i class="fa-solid fa-times-circle"></i> Counterfeit Detected';
            confidenceFill.className = 'progress-fill fill-danger';
        }

        // Setup Confidence Meter
        confidenceValue.textContent = data.confidence + '%';
        // Small delay for animation effect
        setTimeout(() => {
            confidenceFill.style.width = data.confidence + '%';
        }, 100);

        // Setup Visualizations
        if (data.visualizations) {
            visGray.src = 'data:image/jpeg;base64,' + data.visualizations.grayscale;
            visEdge.src = 'data:image/jpeg;base64,' + data.visualizations.edges;
            visEnhance.src = 'data:image/jpeg;base64,' + data.visualizations.enhanced;
        }
    }
});
