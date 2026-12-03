// ThesisFinder - Vanilla JavaScript Application

// State
let currentPage = 1;
const pageSize = 10;
let lastResults = [];
let lastTotal = 0;
let activeFilters = {};
let currentQuery = '';

// DOM Elements (cached after DOMContentLoaded)
let queryInput, searchBtn, resultsCount, searchTime, resultsList, statsBar;
let prevBtn, nextBtn, pageInfo, pagination;
let modalOverlay, modalClose, modalTitle, modalAbstract, modalAuthors, modalMeta, modalLink;
let categoryList, yearMinInput, yearMaxInput, authorInput, applyFiltersBtn;
let mobileMenuToggle, sidebar, mobileOverlay;

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    cacheElements();
    attachEventListeners();
    loadFilters();
});

function cacheElements() {
    queryInput = document.getElementById('query-input');
    searchBtn = document.getElementById('search-btn');
    resultsCount = document.getElementById('results-count');
    searchTime = document.getElementById('search-time');
    resultsList = document.getElementById('results-list');
    statsBar = document.getElementById('stats-bar');
    
    prevBtn = document.getElementById('prev-btn');
    nextBtn = document.getElementById('next-btn');
    pageInfo = document.getElementById('page-info');
    pagination = document.getElementById('pagination');
    
    modalOverlay = document.getElementById('modal-overlay');
    modalClose = document.getElementById('modal-close');
    modalTitle = document.getElementById('modal-title');
    modalAbstract = document.getElementById('modal-abstract');
    modalAuthors = document.getElementById('modal-authors');
    modalMeta = document.getElementById('modal-meta');
    modalLink = document.getElementById('modal-link');
    
    categoryList = document.getElementById('category-list');
    yearMinInput = document.getElementById('year-min');
    yearMaxInput = document.getElementById('year-max');
    authorInput = document.getElementById('author-input');
    applyFiltersBtn = document.getElementById('apply-filters-btn');
    
    // Mobile menu elements
    mobileMenuToggle = document.getElementById('mobile-menu-toggle');
    sidebar = document.getElementById('sidebar');
    mobileOverlay = document.getElementById('mobile-overlay');
}

function attachEventListeners() {
    searchBtn.addEventListener('click', () => performSearch(1));
    queryInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') performSearch(1);
    });
    
    prevBtn.addEventListener('click', handlePrevious);
    nextBtn.addEventListener('click', handleNext);
    
    applyFiltersBtn.addEventListener('click', () => {
        if (currentQuery) {
            performSearch(1);
            closeMobileMenu(); // Close menu after applying filters on mobile
        }
    });
    
    modalClose.addEventListener('click', closeModal);
    modalOverlay.addEventListener('click', (e) => {
        if (e.target === modalOverlay) closeModal();
    });
    
    // Mobile menu toggle
    mobileMenuToggle.addEventListener('click', toggleMobileMenu);
    mobileOverlay.addEventListener('click', closeMobileMenu);
}

// Mobile menu functions
function toggleMobileMenu() {
    sidebar.classList.toggle('mobile-open');
    mobileOverlay.classList.toggle('active');
    
    // Update toggle button icon
    if (sidebar.classList.contains('mobile-open')) {
        mobileMenuToggle.textContent = '✕';
    } else {
        mobileMenuToggle.textContent = '☰';
    }
}

function closeMobileMenu() {
    sidebar.classList.remove('mobile-open');
    mobileOverlay.classList.remove('active');
    mobileMenuToggle.textContent = '☰';
}

// Load filter options from API
async function loadFilters() {
    try {
        const response = await fetch('/api/v1/filters/');
        if (!response.ok) throw new Error('Failed to load filters');
        
        const data = await response.json();
        
        // Populate categories
        categoryList.innerHTML = '';
        const sortedCategories = data.primary_categories.sort((a, b) => b.count - a.count);
        
        sortedCategories.forEach(cat => {
            const div = document.createElement('div');
            div.className = 'category-item';
            
            const checkbox = document.createElement('input');
            checkbox.type = 'checkbox';
            checkbox.id = `cat-${cat.name}`;
            checkbox.value = cat.name;
            
            const label = document.createElement('label');
            label.htmlFor = `cat-${cat.name}`;
            label.textContent = `${cat.name} (${cat.count.toLocaleString()})`;
            
            div.appendChild(checkbox);
            div.appendChild(label);
            categoryList.appendChild(div);
        });
        
        // Note: Total papers element removed from UI
    } catch (error) {
        console.error('Error loading filters:', error);
        categoryList.innerHTML = '<p class="loading">Failed to load categories</p>';
    }
}

// Perform search
async function performSearch(page = 1) {
    const query = queryInput.value.trim();
    
    if (!query) {
        alert('Please enter a search query');
        return;
    }
    
    currentQuery = query;
    currentPage = page;
    
    // Build request body
    const requestBody = {
        query: query,
        top_k: pageSize,
        skip: (page - 1) * pageSize,
    };
    
    // Year range
    const yearMin = parseInt(yearMinInput.value);
    const yearMax = parseInt(yearMaxInput.value);
    if (!isNaN(yearMin)) requestBody.year_min = yearMin;
    if (!isNaN(yearMax)) requestBody.year_max = yearMax;
    
    // Selected categories - filter by primary_category
    const selectedCategories = Array.from(
        categoryList.querySelectorAll('input[type="checkbox"]:checked')
    ).map(cb => cb.value);
    if (selectedCategories.length > 0) {
        requestBody.primary_categories = selectedCategories;
    }
    
    // Author
    const author = authorInput.value.trim();
    if (author) {
        requestBody.authors = [author];
    }
    
    // Show loading state
    resultsList.innerHTML = '<div class="empty-state"><p>Searching...</p></div>';
    searchBtn.disabled = true;
    
    try {
        const response = await fetch('/api/v1/search/', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(requestBody),
        });
        
        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.detail || 'Search failed');
        }
        
        const data = await response.json();
        
        lastResults = data.results;
        lastTotal = data.total_results;
        
        // Update stats bar
        resultsCount.textContent = `${data.total_results} results`;
        searchTime.textContent = `${data.search_time_ms} ms`;
        statsBar.style.display = 'flex';
        
        // Render results
        if (data.results.length === 0) {
            resultsList.innerHTML = '<div class="empty-state"><p>No papers found matching your query</p></div>';
            pagination.style.display = 'none';
        } else {
            renderResults(data.results);
            updatePagination();
        }
    } catch (error) {
        console.error('Search error:', error);
        resultsList.innerHTML = `<div class="error-state"><p>Error: ${error.message}</p></div>`;
        statsBar.style.display = 'none';
        pagination.style.display = 'none';
    } finally {
        searchBtn.disabled = false;
    }
}

// Render results as cards
function renderResults(papers) {
    resultsList.innerHTML = '';
    
    papers.forEach(paper => {
        const card = document.createElement('div');
        card.className = 'paper-card';
        
        // Truncate title
        const title = paper.title.length > 80 
            ? paper.title.substring(0, 80) + '...' 
            : paper.title;
        
        // Format authors (first 3)
        const authors = paper.authors.slice(0, 3).join(', ') 
            + (paper.authors.length > 3 ? ', ...' : '');
        
        // Truncate abstract
        const abstract = paper.abstract.length > 200 
            ? paper.abstract.substring(0, 200) + '...' 
            : paper.abstract;
        
        card.innerHTML = `
            <h3>${escapeHtml(title)}</h3>
            <div class="paper-meta">
                <span class="paper-score">Score: ${paper.score.toFixed(2)}</span>
                <span>Year: ${paper.year || 'N/A'}</span>
                <span>Category: ${paper.primary_category || 'N/A'}</span>
            </div>
            <p class="paper-authors">${escapeHtml(authors)}</p>
            <p class="paper-abstract">${escapeHtml(abstract)}</p>
            <button class="btn btn-primary view-details-btn">View Details</button>
        `;
        
        // Attach event listener to view details button
        const viewBtn = card.querySelector('.view-details-btn');
        viewBtn.addEventListener('click', () => showDetail(paper));
        
        resultsList.appendChild(card);
    });
}

// Show paper detail modal
function showDetail(paper) {
    modalTitle.textContent = paper.title;
    modalAbstract.textContent = paper.abstract;
    modalAuthors.textContent = 'Authors: ' + paper.authors.join(', ');
    modalMeta.textContent = `Year: ${paper.year || 'N/A'} | Categories: ${paper.categories.join(', ')}`;
    modalLink.href = `https://arxiv.org/abs/${paper.id}`;
    modalOverlay.style.display = 'flex';
}

function closeModal() {
    modalOverlay.style.display = 'none';
}

// Pagination handlers
function handlePrevious() {
    if (currentPage > 1) {
        performSearch(currentPage - 1);
    }
}

function handleNext() {
    if (lastResults.length >= pageSize) {
        performSearch(currentPage + 1);
    }
}

function updatePagination() {
    pagination.style.display = 'flex';
    pageInfo.textContent = `Page ${currentPage}`;
    
    // Disable previous on first page
    prevBtn.disabled = currentPage === 1;
    
    // Disable next if we got less than pageSize results
    nextBtn.disabled = lastResults.length < pageSize;
}

// Utility: escape HTML to prevent XSS
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}
