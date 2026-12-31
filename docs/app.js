// CueDeck Documentation Portal Progressive Enhancements
// All content remains readable and navigable with JavaScript disabled.

(function () {
  'use strict';

  // 1. Mobile Navigation Drawer
  var menuBtn = document.querySelector('[data-nav-toggle]');
  var sidebar = document.querySelector('[data-sidebar]');
  var backdrop = document.querySelector('[data-nav-backdrop]');

  function setDrawerOpen(open, restoreFocus) {
    if (!sidebar || !menuBtn) return;
    sidebar.classList.toggle('is-open', open);
    if (backdrop) backdrop.classList.toggle('is-open', open);
    menuBtn.setAttribute('aria-expanded', open ? 'true' : 'false');

    if (open) {
      var firstLink = sidebar.querySelector('a, button');
      if (firstLink && typeof firstLink.focus === 'function') {
        firstLink.focus();
      }
    } else if (restoreFocus && typeof menuBtn.focus === 'function') {
      menuBtn.focus();
    }
  }

  if (menuBtn && sidebar) {
    menuBtn.addEventListener('click', function () {
      var isOpen = sidebar.classList.contains('is-open');
      setDrawerOpen(!isOpen, isOpen);
    });

    sidebar.addEventListener('click', function (e) {
      var target = e.target;
      if (target && target.closest && target.closest('.nav-link, .nav-sub-link')) {
        if (sidebar.classList.contains('is-open')) {
          setDrawerOpen(false, false);
        }
      }
    });
  }

  if (backdrop) {
    backdrop.addEventListener('click', function () {
      setDrawerOpen(false, true);
    });
  }

  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && sidebar && sidebar.classList.contains('is-open')) {
      setDrawerOpen(false, true);
    }
  });

  // 2. 1-Click Copy Buttons on Code Blocks (with execCommand fallback and visible failure state)
  function fallbackCopyText(text) {
    var ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.top = '-9999px';
    ta.style.left = '-9999px';
    document.body.appendChild(ta);
    ta.select();
    var ok = false;
    try {
      ok = document.execCommand('copy');
    } catch (_err) {
      ok = false;
    }
    document.body.removeChild(ta);
    return ok;
  }

  var copyButtons = document.querySelectorAll('[data-copy-target]');
  copyButtons.forEach(function (btn) {
    btn.addEventListener('click', function () {
      var block = btn.closest('.code-block');
      if (!block) return;
      var codeEl = block.querySelector('pre code') || block.querySelector('pre');
      if (!codeEl) return;
      var text = codeEl.textContent || '';
      var orig = btn.getAttribute('data-orig-label') || btn.textContent || 'Copy';
      btn.setAttribute('data-orig-label', orig);

      function showStatus(label, cssClass) {
        btn.textContent = label;
        btn.classList.remove('is-copied', 'is-copy-failed');
        if (cssClass) btn.classList.add(cssClass);
        window.setTimeout(function () {
          btn.textContent = orig;
          btn.classList.remove('is-copied', 'is-copy-failed');
        }, 1600);
      }

      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard
          .writeText(text)
          .then(function () {
            showStatus('Copied', 'is-copied');
          })
          .catch(function () {
            if (fallbackCopyText(text)) {
              showStatus('Copied', 'is-copied');
            } else {
              showStatus('Copy failed', 'is-copy-failed');
            }
          });
      } else if (fallbackCopyText(text)) {
        showStatus('Copied', 'is-copied');
      } else {
        showStatus('Copy failed', 'is-copy-failed');
      }
    });
  });
})();
