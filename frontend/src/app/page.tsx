"use client";

import React, { useState, lazy, Suspense } from "react";

// Lazy-load the heavy 3D viewer
const Thorax3DViewer = lazy(() => import("@/components/Thorax3DViewer"));

const getFindingDescription = (name: string) => {
  const map: Record<string, string> = {
    'Atelectasis': 'Partial lung collapse detected',
    'Cardiomegaly': 'Heart shadow enlargement',
    'Consolidation': 'Pulmonary fluid accumulation',
    'Edema': 'Vascular congestion indicators',
    'Pleural Effusion': 'Pleural cavity fluid pooling'
  };
  return map[name] || 'Neurological boundary detected';
};

export default function Home() {
  const [frontal, setFrontal] = useState<File | null>(null);
  const [lateral, setLateral] = useState<File | null>(null);
  
  const [frontalPreview, setFrontalPreview] = useState<string | null>(null);
  const [lateralPreview, setLateralPreview] = useState<string | null>(null);
  
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState<Record<string, number> | null>(null);
  const [heatmaps, setHeatmaps] = useState<{frontal: string, lateral: string, hotspots: any[]} | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedPathology, setSelectedPathology] = useState<string | null>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>, view: 'frontal' | 'lateral') => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      const url = URL.createObjectURL(file);
      if (view === 'frontal') {
        setFrontal(file);
        setFrontalPreview(url);
      } else {
        setLateral(file);
        setLateralPreview(url);
      }
      setResults(null);
      setHeatmaps(null);
      setError(null);
      setSelectedPathology(null);
    }
  };

  const handlePredict = async () => {
    if (!frontal || !lateral) return;
    setLoading(true);
    setError(null);
    setResults(null);
    setHeatmaps(null);

    const formData = new FormData();
    formData.append("frontal", frontal);
    formData.append("lateral", lateral);

    try {
      const res = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) throw new Error(`Server returned ${res.status}`);
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      
      setResults(data.predictions);
      if (data.frontal_heatmap && data.lateral_heatmap) {
        setHeatmaps({
          frontal: data.frontal_heatmap,
          lateral: data.lateral_heatmap,
          hotspots: data.hotspots
        });
      }
      
      if (data.predictions && Object.keys(data.predictions).length > 0) {
        const sorted = Object.entries(data.predictions).sort((a, b) => (b[1] as number) - (a[1] as number));
        setSelectedPathology(sorted[0][0]);
      }
    } catch (err: any) {
      if (err.message === 'Failed to fetch') {
        setError("Backend not reachable. Start it with: cd backend && python main.py");
      } else {
        setError(err.message || "Failed to predict");
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      {/* TopAppBar */}
      <header className="bg-[#0b1326]/60 backdrop-blur-xl border-b border-cyan-500/10 shadow-[0_4px_20px_rgba(34,211,238,0.03)] flex justify-between items-center w-full px-8 py-4 fixed top-0 z-50">
        <div className="flex items-center gap-3">
          <span className="material-symbols-outlined text-cyan-400 text-2xl">clinical_notes</span>
          <h1 className="font-headline text-xl font-bold tracking-tighter text-cyan-400 drop-shadow-[0_0_8px_rgba(34,211,238,0.4)]">
            The Clinical Holograph
          </h1>
        </div>
        <nav className="hidden md:flex items-center space-x-8">
          <a className="text-cyan-300 font-medium font-headline text-sm tracking-wide hover:text-cyan-200" href="#">Diagnostics</a>
          <a className="text-slate-500 font-headline text-sm tracking-wide hover:text-cyan-200 transition-colors" href="#">Patients</a>
          <a className="text-slate-500 font-headline text-sm tracking-wide hover:text-cyan-200 transition-colors" href="#">Archives</a>
        </nav>
        <div className="flex items-center gap-4">
          <div className="text-right hidden sm:block">
            <p className="text-[10px] uppercase tracking-widest text-slate-500 font-bold">System Status</p>
            <p className="text-xs text-cyan-400 font-medium whitespace-nowrap">Neural Core Active</p>
          </div>
          <div className="w-10 h-10 rounded-full border border-cyan-400/20 p-0.5 overflow-hidden flex-shrink-0">
             <div className="w-full h-full bg-cyan-900 rounded-full flex items-center justify-center">
               <span className="material-symbols-outlined text-cyan-300 text-sm">neurology</span>
             </div>
          </div>
        </div>
      </header>

      {/* NavigationDrawer (Sidebar) */}
      <aside className="fixed left-0 top-0 h-full w-72 bg-[#0b1326]/80 backdrop-blur-2xl border-r border-cyan-500/10 shadow-[10px_0_30px_rgba(0,0,0,0.5)] flex flex-col pt-24 pb-8 z-40 hidden md:flex">
        <div className="px-6 mb-8">
          <h2 className="font-headline text-xs font-medium uppercase tracking-widest text-cyan-400 mb-6">CORE INTELLIGENCE</h2>
          {/* Patient Mini Card */}
          <div className="bg-surface-container-high rounded-lg p-4 mb-8 border border-outline-variant/20 glow-border-primary relative overflow-hidden">
            <div className="absolute top-0 left-0 w-full h-1 bg-gradient-to-r from-cyan-400 to-indigo-400 opacity-50"></div>
            <p className="text-[10px] uppercase tracking-widest text-slate-500 mb-1">Active Subject</p>
            <p className="font-headline font-bold text-on-surface">ANALYTICS ENGINE</p>
            <p className="text-xs text-slate-400 mt-1">ID: #AI-999</p>
            <div className="flex gap-2 mt-3">
              <span className="px-2 py-0.5 rounded-sm bg-cyan-400/10 text-cyan-400 text-[9px] font-bold">THORAX</span>
              <span className="px-2 py-0.5 rounded-sm bg-cyan-500/10 text-cyan-400 text-[9px] font-bold">ONLINE</span>
            </div>
          </div>
        </div>
        <nav className="flex-1 space-y-1">
          <a className="flex items-center gap-4 px-6 py-4 text-slate-400 hover:bg-slate-800/30 hover:text-cyan-300 transition-all duration-300" href="#">
            <span className="material-symbols-outlined">person</span>
            <span className="font-headline text-xs font-medium uppercase tracking-widest">Patient Details</span>
          </a>
          <a className="flex items-center gap-4 px-6 py-4 text-slate-400 hover:bg-slate-800/30 hover:text-cyan-300 transition-all duration-300" href="#">
            <span className="material-symbols-outlined">history</span>
            <span className="font-headline text-xs font-medium uppercase tracking-widest">Study History</span>
          </a>
          <a className="flex items-center gap-4 px-6 py-4 bg-cyan-500/10 text-cyan-400 border-r-2 border-cyan-400 transition-all duration-300" href="#">
            <span className="material-symbols-outlined">radiology</span>
            <span className="font-headline text-xs font-medium uppercase tracking-widest">Radiograph Analysis</span>
          </a>
        </nav>
        <div className="px-6 mt-auto">
          <div className="p-4 bg-cyan-400/5 rounded-lg border border-cyan-400/10">
            <div className="flex items-center justify-between mb-2">
              <span className="text-[10px] text-cyan-400/60 font-bold uppercase">AI Integrity</span>
              <span className="text-[10px] text-cyan-400 font-bold">99.8%</span>
            </div>
            <div className="h-1 bg-surface-container-highest rounded-full overflow-hidden">
              <div className="h-full bg-cyan-400 w-[99.8%] shadow-[0_0_8px_#8aebff]"></div>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content Canvas */}
      <main className="md:ml-72 pt-24 px-8 pb-32">
        {/* Dashboard Header */}
        <header className="flex flex-col md:flex-row md:items-end justify-between gap-6 mb-12">
          <div>
            <nav className="flex items-center gap-2 mb-2">
              <span className="text-[10px] font-bold text-slate-500 uppercase tracking-widest">Analysis</span>
              <span className="material-symbols-outlined text-[12px] text-slate-600">chevron_right</span>
              <span className="text-[10px] font-bold text-cyan-400 uppercase tracking-widest">Thorax Hub</span>
            </nav>
            <h2 className="font-headline text-4xl font-light tracking-tight text-on-surface">Radiograph <span className="font-bold text-cyan-400">Intelligence</span></h2>
            <p className="text-slate-400 mt-2 max-w-xl text-sm leading-relaxed">Neural analysis of posterior-anterior and lateral thoracic captures. System ready for volumetric projection.</p>
          </div>
          <div className="flex gap-4">
            {error && (
              <span className="text-red-400 text-xs uppercase font-bold self-center mr-4">{error}</span>
            )}
            <button 
              onClick={handlePredict}
              disabled={!frontal || !lateral || loading}
              className="bg-gradient-to-r from-cyan-400 to-indigo-500 px-8 py-3 rounded-sm text-xs font-black uppercase tracking-widest text-slate-900 shadow-[0_0_15px_rgba(34,211,238,0.3)] hover:opacity-90 transition-all flex items-center gap-2 disabled:opacity-50 disabled:grayscale disabled:cursor-not-allowed"
            >
              {loading ? (
                <>
                  <span className="material-symbols-outlined text-sm animate-spin">refresh</span> Processing...
                </>
              ) : (
                <>
                  <span className="material-symbols-outlined text-sm">play_arrow</span> Run Full AI Scan
                </>
              )}
            </button>
          </div>
        </header>

        {/* Top Drag-and-Drop Zones */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 mb-8">
          {/* Frontal X-Ray */}
          <label className="glass-panel holographic-shimmer rounded-lg p-1 group cursor-pointer relative block">
            <div className="border-2 border-dashed border-cyan-500/20 group-hover:border-cyan-500/50 rounded-lg h-80 flex flex-col items-center justify-center transition-all overflow-hidden relative">
              <div className="bg-surface-container-lowest w-full h-full absolute inset-0 rounded-lg overflow-hidden flex items-center justify-center">
                {frontalPreview ? (
                   <img src={frontalPreview} className="w-full h-full object-cover opacity-80 mix-blend-screen" alt="Frontal Input" />
                ) : (
                   <div className="absolute inset-0 bg-cyan-900/10 opacity-30 mix-blend-screen"></div>
                )}
                <div className="absolute inset-0 scanline opacity-30 pointer-events-none"></div>
              </div>
              
              {!frontalPreview && (
                <div className="relative z-10 flex flex-col items-center">
                  <div className="w-16 h-16 rounded-full bg-cyan-500/10 flex items-center justify-center mb-4 border border-cyan-500/20 group-hover:scale-110 transition-transform">
                    <span className="material-symbols-outlined text-3xl text-cyan-400">upload_file</span>
                  </div>
                  <p className="font-headline font-bold text-on-surface text-lg">Frontal X-Ray</p>
                  <p className="text-xs text-slate-500 mt-1">Drag and drop PA/AP capture</p>
                </div>
              )}
              <input type="file" accept="image/*" className="hidden" onChange={(e) => handleFileChange(e, 'frontal')} />
            </div>
            <div className="mt-4 px-2 pb-2 flex justify-between items-center">
              <span className="text-[10px] uppercase tracking-widest text-slate-500 font-bold">Standard View</span>
              <span className={`text-[10px] uppercase tracking-widest font-bold ${frontalPreview ? 'text-cyan-400' : 'text-slate-600'}`}>
                {frontalPreview ? 'IMAGE ACQUIRED' : 'WAITING FOR INPUT...'}
              </span>
            </div>
          </label>

          {/* Lateral X-Ray */}
          <label className="glass-panel holographic-shimmer rounded-lg p-1 group cursor-pointer relative block">
            <div className="border-2 border-dashed border-cyan-500/20 group-hover:border-cyan-500/50 rounded-lg h-80 flex flex-col items-center justify-center transition-all overflow-hidden relative">
              <div className="bg-surface-container-lowest w-full h-full absolute inset-0 rounded-lg overflow-hidden flex items-center justify-center">
                {lateralPreview ? (
                   <img src={lateralPreview} className="w-full h-full object-cover opacity-80 mix-blend-screen" alt="Lateral Input" />
                ) : (
                   <div className="absolute inset-0 bg-cyan-900/10 opacity-30 mix-blend-screen"></div>
                )}
                <div className="absolute inset-0 scanline opacity-30 pointer-events-none"></div>
              </div>
              
              {!lateralPreview && (
                <div className="relative z-10 flex flex-col items-center">
                  <div className="w-16 h-16 rounded-full bg-cyan-500/10 flex items-center justify-center mb-4 border border-cyan-500/20 group-hover:scale-110 transition-transform">
                    <span className="material-symbols-outlined text-3xl text-cyan-400">add_a_photo</span>
                  </div>
                  <p className="font-headline font-bold text-on-surface text-lg">Lateral X-Ray</p>
                  <p className="text-xs text-slate-500 mt-1">Side profile thoracic capture</p>
                </div>
              )}
              <input type="file" accept="image/*" className="hidden" onChange={(e) => handleFileChange(e, 'lateral')} />
            </div>
            <div className="mt-4 px-2 pb-2 flex justify-between items-center">
              <span className="text-[10px] uppercase tracking-widest text-slate-500 font-bold">Profile View</span>
              <span className={`text-[10px] uppercase tracking-widest font-bold ${lateralPreview ? 'text-cyan-400' : 'text-slate-600'}`}>
                {lateralPreview ? 'IMAGE ACQUIRED' : 'WAITING FOR INPUT...'}
              </span>
            </div>
          </label>
        </div>

        {/* Bento Grid: Findings & Visualization */}
        {results && (
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-8 animate-in fade-in slide-in-from-bottom-8 duration-700">
            {/* Diagnostic Findings */}
            <section className="xl:col-span-4 flex flex-col gap-6">
              <div className="glass-panel rounded-lg p-8 relative overflow-hidden h-full">
                <div className="absolute top-0 right-0 w-32 h-32 bg-cyan-400/5 blur-3xl rounded-full -mr-16 -mt-16"></div>
                <div className="flex items-center justify-between mb-8">
                  <h3 className="font-headline text-xl font-bold text-on-surface tracking-tight">Diagnostic Findings</h3>
                  <span className="material-symbols-outlined text-cyan-400 text-xl">analytics</span>
                </div>
                
                <div className="space-y-4">
                  {Object.entries(results).map(([pathology, prob]) => {
                    const percentage = (prob * 100).toFixed(0);
                    const isHigh = prob > 0.5;
                    const isActive = selectedPathology === pathology;
                    const barColor = isHigh ? (isActive ? 'bg-cyan-400 shadow-[0_0_15px_rgba(138,235,255,0.8)]' : 'bg-cyan-400 shadow-[0_0_10px_rgba(138,235,255,0.4)]') : 'bg-slate-700';
                    const hoverColor = isActive ? 'bg-surface-bright' : 'hover:bg-slate-800/50';
                    const textColor = isHigh ? 'text-cyan-400' : 'text-slate-400';
                    
                    return (
                      <button 
                        key={pathology}
                        onClick={() => setSelectedPathology(pathology)}
                        className={`w-full text-left rounded-md p-4 transition-all duration-300 ${hoverColor} ${isActive ? 'ring-1 ring-cyan-400/50 bg-slate-800/80 shadow-[0_0_20px_rgba(34,211,238,0.1)]' : 'border border-transparent hover:border-slate-700'}`}
                      >
                        <div className="flex justify-between items-start mb-3">
                          <div>
                            <p className={`text-[11px] font-bold uppercase tracking-widest ${isActive ? 'text-cyan-300' : 'text-slate-500'}`}>
                              {pathology}
                              {isActive && <span className="ml-2 text-[8px] bg-cyan-400/20 text-cyan-300 px-1.5 py-0.5 rounded">FOCUS</span>}
                            </p>
                            <p className="text-slate-300 text-xs mt-1 leading-snug">{getFindingDescription(pathology)}</p>
                          </div>
                          <span className={`text-xl font-headline font-light tracking-tighter ${textColor}`}>{percentage}%</span>
                        </div>
                        <div className="h-1.5 w-full bg-slate-800 rounded-full overflow-hidden shadow-inner">
                          <div className={`h-full ${barColor} transition-all duration-1000 ease-in-out`} style={{ width: `${Math.max(2, prob * 100)}%` }}></div>
                        </div>
                      </button>
                    );
                  })}
                </div>

                <div className="mt-8 pt-6 border-t border-slate-700/50">
                  <div className="flex items-center gap-4">
                    <div className="w-1.5 h-1.5 bg-cyan-400 rounded-full animate-pulse shadow-[0_0_5px_rgba(138,235,255,1)]"></div>
                    <p className="text-xs text-slate-400 font-medium">Neural engine processing complete. Select a pathology to engage holographics.</p>
                  </div>
                </div>
              </div>
            </section>

            {/* 3D Visualization */}
            <section className="xl:col-span-8 h-full min-h-[700px]">
              <div className="glass-panel rounded-lg h-full relative flex flex-col overflow-hidden group border border-cyan-500/20 shadow-[0_0_40px_rgba(0,0,0,0.5)]">
                <div className="p-6 flex items-center justify-between z-10 absolute top-0 w-full pointer-events-none">
                  <div>
                    <h3 className="font-headline text-lg font-bold text-on-surface drop-shadow-md">3D Holographic Visualizer</h3>
                    <p className="text-[10px] text-cyan-400 uppercase tracking-[0.2em] mt-1 font-black drop-shadow-md">Spatial Projection Mode Active</p>
                  </div>
                  <div className="flex gap-2">
                     <div className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse shadow-[0_0_10px_#22d3ee]"></div>
                     <div className="w-2 h-2 rounded-full bg-cyan-400/30"></div>
                     <div className="w-2 h-2 rounded-full bg-cyan-400/30"></div>
                  </div>
                </div>
                
                <div className="flex-1 relative w-full h-full bg-[#02050a]">
                   <div className="absolute inset-0 scanline opacity-20 pointer-events-none z-10"></div>
                   
                   {/* Vignette */}
                   <div className="absolute inset-0 bg-[radial-gradient(circle_at_center,transparent_30%,rgba(2,5,10,0.8)_100%)] pointer-events-none z-10" />

                   <div className="w-full h-full">
                     <Suspense fallback={
                        <div className="w-full h-full flex flex-col items-center justify-center bg-[#02050a]">
                          <div className="w-16 h-16 border-4 border-cyan-500/20 border-t-cyan-400 rounded-full animate-[spin_1.5s_linear_infinite] mb-6"></div>
                          <span className="text-cyan-400 font-headline text-sm tracking-[0.3em] font-medium animate-pulse">BOOTING NEURAL PROJECTION</span>
                        </div>
                     }>
                       <Thorax3DViewer 
                         frontalHeatmap={heatmaps?.frontal ?? ''} 
                         lateralHeatmap={heatmaps?.lateral ?? ''}
                         hotspots={heatmaps?.hotspots ?? []}
                         selectedPathology={selectedPathology}
                       />
                     </Suspense>
                   </div>
                   
                   {/* Data HUD overlay at the bottom */}
                   {selectedPathology && (
                      <div className="absolute bottom-6 left-6 right-6 flex justify-between items-end z-10 pointer-events-none">
                          <div className="bg-[#0b1326]/80 backdrop-blur-md p-3 border border-cyan-500/20 rounded shadow-[0_0_15px_rgba(0,0,0,0.5)]">
                            <div className="flex gap-6">
                              <div className="text-center border-r border-slate-700 pr-6">
                                <p className="text-[9px] text-slate-400 uppercase font-bold tracking-wider mb-1">Active Mode</p>
                                <p className="text-sm text-cyan-400 font-headline font-bold select-none">SCAN</p>
                              </div>
                              <div className="text-center">
                                <p className="text-[9px] text-slate-400 uppercase font-bold tracking-wider mb-1">Target Pathology</p>
                                <p className="text-sm text-cyan-400 font-headline font-bold select-none uppercase tracking-wide">{selectedPathology}</p>
                              </div>
                            </div>
                          </div>
                      </div>
                   )}
                </div>
              </div>
            </section>
          </div>
        )}
      </main>
    </>
  );
}
