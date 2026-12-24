(function(){
  const root = document.documentElement;
  try{ const saved = localStorage.getItem('theme'); if(saved) root.dataset.theme = saved; }catch(_){}
  document.addEventListener('DOMContentLoaded', () => {
    const btn = document.getElementById('themeBtn');
    if(!btn) return;
    btn.addEventListener('click', () => {
      const dark = root.dataset.theme ? root.dataset.theme === 'dark'
                                      : matchMedia('(prefers-color-scheme: dark)').matches;
      root.dataset.theme = dark ? 'light' : 'dark';
      try{ localStorage.setItem('theme', root.dataset.theme); }catch(_){}
    });
  });
})();
function escapeHtml(value){
  if(value === null || value === undefined) return '';
  return String(value).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
