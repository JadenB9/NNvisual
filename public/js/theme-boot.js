// Runs in <head> before paint. The choice lives in localStorage.theme so it
// carries across all of j4den.com, and with nothing saved the page is
// dark. data-theme is always set, to "light" or "dark". A classic script
// rather than a module so it blocks the first paint instead of flashing dark
// at people who chose light.
(function () {
    const root = document.documentElement;

    function wanted() {
        try {
            const saved = localStorage.getItem('theme');
            if (localStorage.getItem('shade') === 'black') root.setAttribute('data-shade', 'black');
            if (saved === 'light') return saved;
        } catch { /* private windows refuse localStorage */ }
        return 'dark';
    }

    function current() {
        return root.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
    }

    function apply(name) {
        root.setAttribute('data-theme', name);
        const page = name === 'light' ? '#ffffff' : root.getAttribute('data-shade') === 'black' ? '#0a0a0a' : '#181a1b';
        document.querySelectorAll('meta[name="theme-color"]').forEach((m) => m.setAttribute('content', page));
        const btn = document.getElementById('theme-toggle');
        if (btn) btn.textContent = name === 'light' ? 'Dark' : 'Light';
    }

    // the canvases listen for this and repaint in the new palette
    function announce() {
        window.dispatchEvent(new CustomEvent('themechange', { detail: current() }));
    }

    apply(wanted());

    window.nnTheme = {
        get: current,
        set(name) {
            apply(name);
            try { localStorage.setItem('theme', name); } catch { /* fine, it just won't stick */ }
            announce();
        },
    };

    document.addEventListener('DOMContentLoaded', () => {
        apply(current()); // the button exists now, so label it
        const btn = document.getElementById('theme-toggle');
        if (btn) btn.addEventListener('click', () => window.nnTheme.set(current() === 'light' ? 'dark' : 'light'));
    });

    // a toggle in another j4den.com tab
    window.addEventListener('storage', (e) => {
        if (e.key !== 'theme') return;
        apply(wanted());
        announce();
    });
})();
