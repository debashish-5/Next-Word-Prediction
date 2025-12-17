const input = document.getElementById('inputText');
const predEl = document.getElementById('prediction');
const clearBtn = document.getElementById('clearBtn');
const predictBtn = document.getElementById('predictBtn');
const tokenizerFile = document.getElementById('tokenizerFile');
const uploadTokBtn = document.getElementById('uploadTokBtn');
const uploadStatus = document.getElementById('uploadStatus');

let timer = null;
function setPrediction(text){
  predEl.textContent = text;
}

async function fetchPrediction(text){
  setPrediction('Loading...');
  try{
    const res = await fetch('/predict', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({text})
    });
    const data = await res.json();
    setPrediction(data.prediction || '(no prediction)');
  }catch(err){
    setPrediction('(error)');
    console.error(err);
  }
}

// Debounce auto-predict while typing
input.addEventListener('input', (e)=>{
  const text = e.target.value;
  if(timer) clearTimeout(timer);
  timer = setTimeout(()=>{
    if(text.trim().length===0){ setPrediction('(type something)'); return; }
    fetchPrediction(text);
  }, 400);
});

predictBtn.addEventListener('click', ()=>{
  const text = input.value;
  fetchPrediction(text);
});

// Upload tokenizer
uploadTokBtn && uploadTokBtn.addEventListener('click', async ()=>{
  if(!tokenizerFile || !tokenizerFile.files || tokenizerFile.files.length===0){
    uploadStatus.textContent = 'No file selected';
    return;
  }
  const file = tokenizerFile.files[0];
  const fd = new FormData();
  fd.append('tokenizer', file);
  uploadStatus.textContent = 'Uploading...';
  try{
    const res = await fetch('/upload-tokenizer', {method:'POST', body: fd});
    const data = await res.json();
    if(data.ok){
      uploadStatus.textContent = 'Tokenizer uploaded';
    }else{
      uploadStatus.textContent = 'Upload failed: ' + (data.error || 'unknown');
    }
  }catch(err){
    uploadStatus.textContent = 'Upload error';
    console.error(err);
  }
});

clearBtn.addEventListener('click', ()=>{
  input.value = '';
  setPrediction('(type something)');
});

// initial focus
input.focus();
