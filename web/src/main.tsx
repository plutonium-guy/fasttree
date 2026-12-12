import { render } from 'preact';
import { App } from './ui/App';
import { keepForOffline } from './ui/offline';
import { applyTheme, savedTheme } from './ui/theme';
import '@fontsource-variable/atkinson-hyperlegible-next/wght.css';
import './ui/styles.css';

applyTheme(savedTheme());
const root = document.getElementById('app');
if (!root) throw new Error('fasttree: #app element missing from index.html');
root.textContent = ''; // the plain copy of the first screen that index.html holds
render(<App />, root);
keepForOffline();
